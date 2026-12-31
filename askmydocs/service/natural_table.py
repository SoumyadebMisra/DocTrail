"""Resolve supported spreadsheet operations from ordinary question wording."""

import calendar
from dataclasses import dataclass, replace
import json
from pathlib import PurePosixPath
import re

from askmydocs.service.conversations import clause_splits, strip_version_tags
from askmydocs.service.query_router import QueryRoute
from askmydocs.service.table_queries import TableFilter, TableQuery
from askmydocs.tables import Sheet, cell_text, is_table, read_tables


_WORD = re.compile(r"[^\W_]+")
_START = r"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
_COUNT = re.compile(_START + r"(?:(?:give\s+(?:me\s+)?|tell\s+me\s+|pair\s+)?(?:the\s+|a\s+)?"
                    r"(?:count(?:\s+of)?|number\s+of|tally\s+of)|(?:tell\s+me\s+)?how\s+many)\b")
_COUNT_SUFFIX = re.compile(_START + r"(?:(?:give(?:\s+me)?|what\s+is|what\s+s)\s+)?(?:the\s+)?"
                           r"(?P<subject>.+)\s+(?:count|tally)$")
_SUM = re.compile(_START + r"(?:(?:what(?:\s+is|\s+s)\s+|give\s+(?:me\s+)?|calculate\s+)"
                  r"(?:the\s+)?|(?:the\s+)?)(?:sum(?:\s+of)?|total|add\s+up|combined)\b")
_FILTER = re.compile(_START + r"(?:find|list|show(?:\s+me)?|filter|pull|get)\b")
_UNSUPPORTED = re.compile(
    r"\b(?:average|median|mean|join|group\s+by|per\s+(?:carrier|month|day|year|category)|distinct|unique|"
    r"maximum|minimum|highest|lowest|greater\s+than|less\s+than|at\s+least|at\s+most|"
    r"(?:over|under|above|below|before|after)\s+\d+|except|excluding|between|not|without|or)\b"
)
_TABLE_WORD = re.compile(r"\b(?:spreadsheet|sheet|worksheet|workbook|table|rows?|records?|entries|xlsx|csv)\b")
_PROSE = re.compile(r"\b(?:polic(?:y|ies)|handbook|procedure|guidelines?|instructions?|manual|guide)\b")
_DURATION = re.compile(r"^how many (?:days|hours|minutes|weeks|months|years)\b")
_FILE = re.compile(r'"(?:[^"\\]|\\.)*"|[\w./-]+\.(?:xlsx|csv)\b', re.IGNORECASE)
_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')
_SHEET_AFTER = re.compile(r'\b(?:(?:in|from|of)\s+(?:the\s+)?)?(?:sheet|worksheet)\s+'
                          r'(?P<name>"(?:[^"\\]|\\.)*"|(?!(?:where|with|and)\b)[\w-]+)', re.IGNORECASE)
_SHEET_BEFORE = re.compile(r'\b(?:in|from|of)\s+(?:the\s+)?'
                           r'(?P<name>"(?:[^"\\]|\\.)*"|[\w-]+(?:[ \t]+[\w-]+){0,5}?)'
                           r'\s+(?:sheet|worksheet)\b', re.IGNORECASE)
_MORE_SPLITS = re.compile(
    r'''"(?:[^"\\]|\\.)*"|'[^']*'|(?P<split>,?\s+then\s+|\s+alongside\s+|\s+together\s+with\s+|'''
    r'''\s+with\s+(?=(?:the|our)\s+policy\b)|,?\s+and\s+(?=(?:give|count|total|sum|list|find|pull)\b))''',
    re.IGNORECASE,
)
_MONTHS = {name.casefold(): f"{index:02}" for index, name in enumerate(calendar.month_name) if index}
_FILLER = frozenset((
    "a", "all", "and", "are", "at", "by", "column", "columns", "did", "do", "file", "for", "from", "have", "in", "is", "marked",
    "of", "on", "only", "records", "record", "receive", "received", "rows", "row", "entries", "entry", "sheet",
    "spreadsheet", "table", "the", "there", "was", "we", "were", "where", "with", "workbook", "worksheet",
))


def _words(text):
    return tuple(_WORD.findall(text.casefold()))


def _spots(tokens, phrase):
    size = len(phrase)
    if size:
        yield from (index for index in range(len(tokens) - size + 1)
                    if tuple(tokens[index:index + size]) == phrase)


def _clear(tokens, start, size):
    tokens[start:start + size] = [""] * size


def _has(tokens, phrase):
    return next(_spots(tokens, phrase), None) is not None


@dataclass(frozen=True)
class Table:
    path: str
    name: str
    columns: tuple[str, ...]
    sheets: tuple[Sheet, ...]

    @property
    def title(self):
        return PurePosixPath(self.path).stem if self.name == "CSV" else self.name

    @property
    def names(self):
        title = _words(self.title)
        if title and len(title[-1]) > 3 and title[-1].endswith("s"):
            return title, (*title[:-1], title[-1][:-1])
        return (title,)


def _tables(snapshots):
    common = None
    for _, documents in snapshots:
        current = {
            (path, sheet.name): sheet for path, content in documents.items() if is_table(path)
            for sheet in read_tables(content, path)
        }
        common = ({key: (sheet,) for key, sheet in current.items()} if common is None else {
            key: (*sheets, current[key]) for key, sheets in common.items() if key in current
        })
        if not common:
            return []
    return [
        Table(path, name, tuple(column for column in sheets[0].columns
                                if all(column in sheet.columns for sheet in sheets[1:])), sheets)
        for (path, name), sheets in (common or {}).items()
    ]


def _clarify(message):
    return QueryRoute(needs_table_input=True, table_problem=message)


def _operation(text):
    for name, pattern in (("count", _COUNT), ("sum", _SUM), ("filter", _FILTER)):
        if match := pattern.match(text):
            return name, text[match.end():].strip()
    if match := _COUNT_SUFFIX.fullmatch(text):
        return "count", match["subject"]
    return None, ""


def _column_phrases(column):
    words = _words(column)
    if words and not words[-1].endswith("s"):
        return words, (*words[:-1], words[-1] + "s")
    return (words,)


def _unquote(value):
    if value.startswith('"'):
        try:
            return json.loads(value)
        except ValueError:
            return value[1:-1]
    return value


def _named_sheet(clause, tables):
    # Ignore the word "sheet" when it occurs inside quoted cell data.
    quoted = list(_QUOTED.finditer(clause))
    for pattern in (_SHEET_BEFORE, _SHEET_AFTER):
        for match in pattern.finditer(clause):
            if any(item.start() <= match.start() < item.end() for item in quoted):
                continue
            name = _unquote(match["name"])
            if match["name"].startswith('"') or pattern is _SHEET_BEFORE:
                return [table for table in tables if table.name.casefold() == name.casefold()]
            after = clause[match.start("name"):].casefold()
            return [table for table in tables if re.match(re.escape(table.name.casefold()) + r"(?![\w-])", after)]
    return None


def _select_table(clause, tokens, tables):
    if not tables:
        return None, "I couldn’t find a spreadsheet shared by the selected versions. Choose a version with the sheet you want."
    file_refs = []
    for match in _FILE.finditer(clause):
        value = _unquote(match[0])
        if is_table(value):
            file_refs.append(value)
    paths = {
        table.path for table in tables for ref in file_refs
        if ref.casefold() in {table.path.casefold(), PurePosixPath(table.path).name.casefold()}
    }
    if file_refs and any(
        not any(ref.casefold() in {path.casefold(), PurePosixPath(path).name.casefold()} for path in paths)
        for ref in file_refs
    ):
        return None, "I couldn’t find that spreadsheet in every selected version. Which file should I use?"
    if len(paths) > 1:
        return None, "Which spreadsheet should I use? Name one file and sheet."

    candidates = [table for table in tables if not paths or table.path in paths]
    explicit = _named_sheet(clause, candidates)
    if explicit == []:
        return None, "I couldn’t find that sheet in every selected version. Which sheet should I use?"
    named = explicit if explicit else [
        table for table in candidates if any(_has(tokens, phrase) for phrase in table.names)
    ]
    if named:
        candidates = named
    elif not paths and not _TABLE_WORD.search(" ".join(tokens)):
        columns = [table for table in candidates if any(
            _has(tokens, phrase) for column in table.columns for phrase in _column_phrases(column)
        )]
        if columns:
            candidates = columns
    if len(candidates) != 1:
        names = ", ".join(f"{table.name} in {table.path}" for table in candidates[:3])
        message = "Which spreadsheet and sheet should I use?"
        if names:
            message += f" Available choices include {names}."
        return None, message
    return candidates[0], None


def _month_filter(tokens, table, mentioned):
    months = [index for index, token in enumerate(tokens) if token in _MONTHS]
    if not months:
        return None
    date_columns = [column for column in table.columns
                    if "date" in _words(column) or _words(column) in (("received",), ("received", "on"))]
    specified = [column for column in date_columns if column in mentioned]
    if len(months) != 1 or len(specified or date_columns) != 1:
        raise ValueError("Which date column and month should I use? Include the year if you mean a specific year.")
    index = months[0]
    month = _MONTHS[tokens[index]]
    year = tokens[index + 1] if index + 1 < len(tokens) and re.fullmatch(r"\d{4}", tokens[index + 1]) else ""
    _clear(tokens, index, 2 if year else 1)
    return TableFilter((specified or date_columns)[0], "month", f"{year}-{month}" if year else month)


def _mentioned_columns(tokens, table):
    mentioned = set()
    ids = [column for column in table.columns if _words(column)[-1:] == ("id",)]
    for column in sorted(table.columns, key=lambda name: len(_words(name)), reverse=True):
        phrases = _column_phrases(column)
        if ids == [column]:
            phrases = (*phrases, ("id",))
        for phrase in phrases:
            for start in list(_spots(tokens, phrase)):
                mentioned.add(column)
                _clear(tokens, start, len(phrase))
    return mentioned


def _value_candidates(tokens, table, columns, *, allow_numbers, literals=()):
    matches = {}
    present = set(tokens) - {""}
    remaining = present - _FILLER
    if not remaining:
        return matches
    for sheet in table.sheets:
        positions = [(index, name) for index, name in enumerate(sheet.columns) if name in columns]
        for row in sheet.rows:
            for index, column in positions:
                value = cell_text(row.values[index])
                if not allow_numbers and value.isdecimal():
                    continue
                phrase = _words(value)
                quoted = [literal for literal in literals if _words(literal) == phrase]
                if quoted and value.casefold() not in quoted:
                    continue
                if phrase and phrase[0] in present and (len(phrase) > 1 or phrase[0] in remaining):
                    for start in _spots(tokens, phrase):
                        matches.setdefault((start, len(phrase)), {})[(column, value.casefold())] = value
    return matches


def _value_filters(tokens, matches):
    filters = []
    for (start, size), options in sorted(matches.items(), key=lambda item: (item[0][0], -item[0][1])):
        if not all(tokens[start:start + size]):
            continue
        if len(options) != 1:
            raise ValueError("Which column and exact value should I filter on?")
        (column, _), value = next(iter(options.items()))
        filters.append(TableFilter(column, "=", value))
        _clear(tokens, start, size)
    return filters


def _plan_clause(clause, tables):
    clause = strip_version_tags(clause)
    tokens = list(_words(clause))
    literals = tuple(_unquote(match[0]).casefold() for match in _QUOTED.finditer(clause))
    text = " ".join(tokens)
    operation, operands = _operation(text)
    table_words = bool(_TABLE_WORD.search(text))
    anchored = table_words or any(
        _has(tokens, phrase) for table in tables
        for phrase in (*table.names, *(_words(column) for column in table.columns))
    )
    if _DURATION.match(text) and not table_words:
        return None
    if _PROSE.search(text) and not table_words:
        return None
    if (_UNSUPPORTED.search(text) or re.search(r"[<>≠≤≥]|!=|(?<![\w])-\d|\b\d+[.,]\d", clause)) and anchored:
        return _clarify("I can count rows, add one numeric column, or filter by exact values. "
                        "Which of those would you like to use?")
    if operation is None or not anchored:
        return None
    tokens = operands.split()
    table, problem = _select_table(clause, tokens, tables)
    if problem:
        return _clarify(problem)

    file = PurePosixPath(table.path)
    file_aliases = {_words(value) for value in (table.path, file.name)}
    aliases = {_words(table.name)}
    if table.name != "CSV" or not any(_has(tokens, alias) for alias in file_aliases):
        aliases.update(table.names)
    for alias in sorted(file_aliases, key=lambda phrase: (-len(phrase), phrase)):
        for start in list(_spots(tokens, alias)):
            _clear(tokens, start, len(alias))
    mentioned = _mentioned_columns(tokens, table)
    sum_column = None
    if operation == "sum":
        # An aggregate field precedes table/filter qualifiers in ordinary sum requests.
        if not mentioned:
            return _clarify(f"Which column should I add in {table.name}? Columns include {', '.join(table.columns[:5])}.")
        target_words = _words(re.split(r"\b(?:for|in|from|where|with)\b", operands, maxsplit=1)[0])
        targets = [name for name in mentioned if any(_has(target_words, phrase)
                   for phrase in _column_phrases(name))]
        if len(targets) != 1:
            return _clarify(f"Which single column should I add in {table.name}?")
        sum_column = targets[0]
        for index, token in enumerate(tokens):
            if token in {"charge", "charges", "value", "values"}:
                tokens[index] = ""
    try:
        if "Carrier" in table.columns:
            for start in list(_spots(tokens, ("carried", "by"))):
                mentioned.add("Carrier")
                _clear(tokens, start, 2)
        month = _month_filter(tokens, table, mentioned)
        if month is not None:
            mentioned.discard(month.column)
        qualified = mentioned - {sum_column}
        candidates = _value_candidates(
            tokens, table, qualified or set(table.columns), allow_numbers=bool(qualified), literals=literals,
        )
        for alias in sorted(aliases, key=lambda phrase: (-len(phrase), phrase)):
            for start in list(_spots(tokens, alias)):
                # A table name can also appear inside a complete cell value such as "Out of stock".
                if not any(at <= start and at + size >= start + len(alias) and size > len(alias)
                           for at, size in candidates):
                    _clear(tokens, start, len(alias))
        filters = _value_filters(tokens, candidates)
    except ValueError as error:
        return _clarify(str(error))
    if month:
        filters.append(month)
    leftovers = [token for token in tokens if token and token not in _FILLER]
    if leftovers and len(leftovers) == 1 and leftovers[0].isdigit() and len(qualified) == 1 and not filters:
        column, = qualified
        if "id" in _words(column) or _words(column) == ("sku",):
            filters.append(TableFilter(column, "=", leftovers.pop()))
    predicates = {item.column for item in filters}
    if (leftovers or len(predicates) != len(filters) or len(filters) > 5
            or (operation == "filter" and not filters) or qualified - predicates):
        action = {"sum": "include", "filter": "show", "count": "count"}[operation]
        return _clarify(f"Which rows in {table.name} should I {action}? "
                        "Name the column and an exact value, or specify a month for a date column.")
    return QueryRoute(table_query=TableQuery(operation, table.path, table.name, sum_column, tuple(filters)))


def _pairs(question):
    yield from clause_splits(question)
    for match in _MORE_SPLITS.finditer(question):
        if match["split"] is not None:
            yield question[:match.start()].strip(), question[match.end():].strip()


def route_natural_table(question, fallback, snapshots):
    versionless = strip_version_tags(question).strip()
    pairs = list(_pairs(versionless))
    clauses = [versionless, *(clause for pair in pairs for clause in pair)]
    if not any(_operation(" ".join(_words(clause)))[0] or _UNSUPPORTED.search(clause.casefold())
               for clause in clauses):
        return fallback
    tables = _tables(snapshots)
    for first, second in pairs:
        for structured, prose in ((first, second), (second, first)):
            if (prose and _PROSE.search(prose.casefold()) and _plan_clause(prose, tables) is None
                    and not any(_plan_clause(part, tables) for pair in _pairs(prose) for part in pair)):
                if route := _plan_clause(structured, tables):
                    return replace(route, document_query=prose)
    return _plan_clause(versionless, tables) or fallback
