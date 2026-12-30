"""Run a small set of exact table questions over authorized snapshots."""

import calendar
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import PurePosixPath
import re
import shlex
import sqlite3

from askmydocs.service.conversations import TABLE_COMMAND, TAG
from askmydocs.service.rag import GroundedAnswer, citation
from askmydocs.tables import cell_text, is_table, read_tables, row_text

_COMMAND_HELP = 'Use /table count in "file.xlsx" sheet "Sheet name" where "Column" = "value".'
_MONTHS = {name.casefold(): f"{index:02}" for index, name in enumerate(calendar.month_name) if index}
_MONTH_COUNT = re.compile(r"how many (.+?) (?:did we receive|were received) in ([a-z]+)(?: (\d{4}))?\??", re.IGNORECASE)
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]{1,3})?", re.IGNORECASE)


@dataclass(frozen=True)
class TableFilter:
    column: str
    operator: str
    value: str


@dataclass(frozen=True)
class TableQuery:
    operation: str
    path: str | None = None
    sheet: str | None = None
    column: str | None = None
    filters: tuple[TableFilter, ...] = ()
    subject: str | None = None
    month: str | None = None


def parse_table_question(question: str) -> TableQuery | None:
    command = TABLE_COMMAND.match(question)
    if command is None:
        match = _MONTH_COUNT.fullmatch(TAG.sub("", question).strip())
        if match and (month := _MONTHS.get(match[2].casefold())):
            return TableQuery("count", subject=match[1], month=f"{match[3]}-{month}" if match[3] else month)
        return None

    try:
        arguments = shlex.split(question[command.end():])
    except ValueError as error:
        raise ValueError(_COMMAND_HELP) from error
    if not arguments:
        raise ValueError(_COMMAND_HELP)
    operation = arguments.pop(0).lower()
    if operation not in ("count", "sum", "filter"):
        raise ValueError("Use /table with count, sum, or filter.")
    column = arguments.pop(0) if operation == "sum" and arguments else None
    if len(arguments) < 2 or arguments[0].lower() != "in":
        raise ValueError(_COMMAND_HELP)
    path = arguments[1]
    rest = arguments[2:]
    sheet = None
    if len(rest) >= 2 and rest[0].lower() == "sheet":
        sheet, rest = rest[1], rest[2:]
    filters = []
    if rest:
        if rest[0].lower() != "where":
            raise ValueError(_COMMAND_HELP)
        rest = rest[1:]
        while True:
            if len(rest) < 3 or rest[1].lower() not in ("=", "month"):
                raise ValueError('Use a filter like where "Status" = "Approved" or where "Date" month "2026-03".')
            filters.append(TableFilter(rest[0], rest[1].lower(), rest[2]))
            if len(rest) == 3:
                break
            if len(filters) >= 5 or rest[3].lower() != "and":
                raise ValueError("Join up to five filters with and.")
            rest = rest[4:]
    return TableQuery(operation, path, sheet, column, tuple(filters))


def _normalized(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def _choose_sheet(query, documents):
    if query.path is not None:
        if not is_table(query.path) or query.path not in documents:
            raise ValueError(f"Choose an Excel or CSV file in the selected version. {_COMMAND_HELP}")
        sheets = read_tables(documents[query.path], query.path)
        matching = [sheet for sheet in sheets if query.sheet is None or sheet.name.casefold() == query.sheet.casefold()]
        if len(matching) != 1:
            raise ValueError("Choose one sheet using sheet followed by its name in quotes.")
        return query.path, matching[0]

    subject = _normalized(query.subject)
    matching = []
    for path, content in documents.items():
        if not is_table(path):
            continue
        for sheet in read_tables(content, path):
            title = PurePosixPath(path).stem if sheet.name == "CSV" else sheet.name
            if _normalized(title) == subject:
                matching.append((path, sheet))
    if len(matching) != 1:
        raise ValueError(f"Could not identify one sheet named {query.subject!r}. {_COMMAND_HELP}")
    return matching[0]


def _month_key(value):
    try:
        if len(value) > 10 and value[10] not in ("T", " "):
            return None
        return date.fromisoformat(value[:10]).isoformat()[:7]
    except ValueError:
        return None


class _ExactSum:
    def __init__(self):
        self.total = Decimal(0)
        self.invalid = False

    def step(self, value):
        value = value.strip()
        if not value:
            return
        if len(value) > 64 or not _DECIMAL.fullmatch(value):
            self.invalid = True
            return
        with localcontext() as context:
            context.prec = 800
            self.total += Decimal(value)

    def finalize(self):
        if self.invalid:
            return None
        result = format(self.total, "f")
        return result.rstrip("0").rstrip(".") if "." in result else result


def _run_table(query, sheet):
    columns = {name.casefold(): f"c{index}" for index, name in enumerate(sheet.columns)}

    def identifier(name):
        if name is None or name.casefold() not in columns:
            raise ValueError(f"Choose a column from {', '.join(sheet.columns)}.")
        return columns[name.casefold()]

    filters = query.filters
    if query.month:
        date_columns = [name for name in sheet.columns
                        if "date" in _normalized(name).split() or _normalized(name) in {"received", "received on"}]
        if len(date_columns) != 1:
            raise ValueError('Choose the date column explicitly with where "Column" month "2026-03".')
        filters = (TableFilter(date_columns[0], "month", query.month),)

    predicates, values = [], []
    for clause in filters:
        key = identifier(clause.column)
        if clause.operator == "=":
            predicates.append(f"fold({key}) = ?")
            values.append(clause.value.casefold())
        else:
            if not re.fullmatch(r"(?:\d{4}-)?(?:0[1-9]|1[0-2])", clause.value):
                raise ValueError('Use a month like "2026-03" or "03".')
            month = f"month_key({key})"
            predicates.append(f"{month if len(clause.value) == 7 else f'substr({month}, 6, 2)'} = ?")
            values.append(clause.value)
    where = " WHERE " + " AND ".join(predicates) if predicates else ""
    selection = "count(*), min(row_number), max(row_number)"
    if query.operation == "sum":
        selection += f", decimal_sum({identifier(query.column)})"

    with closing(sqlite3.connect(":memory:")) as db:
        db.create_function("fold", 1, str.casefold, deterministic=True)
        db.create_function("month_key", 1, _month_key, deterministic=True)
        db.create_aggregate("decimal_sum", 1, _ExactSum)
        # Identifiers are internal positions. Values always go through bound parameters.
        definition = ", ".join(f"{key} TEXT NOT NULL" for key in columns.values())
        db.execute(f"CREATE TABLE records(row_number INTEGER PRIMARY KEY, {definition})")
        placeholders = ", ".join("?" for _ in range(len(columns) + 1))
        db.executemany(f"INSERT INTO records VALUES ({placeholders})", (
            (row.number, *(cell_text(value) for value in row.values)) for row in sheet.rows
        ))
        count, first, last, *results = db.execute(f"SELECT {selection} FROM records{where}", values).fetchone()
        preview = []
        if query.operation == "filter":
            preview = [number for (number,) in db.execute(
                f"SELECT row_number FROM records{where} ORDER BY row_number LIMIT 5", values,
            )]

    if query.operation == "sum" and count and results[0] is None:
        raise ValueError(f"Some matching values in {query.column!r} are nonnumeric or unavailable.")
    summary = f"{count:,} matching {'row' if count == 1 else 'rows'}"
    if query.operation == "sum":
        summary = f"Sum of {query.column}: {results[0] or '0'} across {summary}"
    month_filters = [clause.value for clause in filters if clause.operator == "month"]
    if len(month_filters) == 1:
        month_value = month_filters[0]
        month = calendar.month_name[int(month_value[-2:])]
        period = f"{month} {month_value[:4]}" if len(month_value) == 7 else f"{month} across all years"
        summary += f" in {period}"
    if preview:
        summary += f". The first {len(preview)} {'match is' if len(preview) == 1 else 'matches are'} in Retrieved evidence"
    last_row = sheet.rows[-1].number if sheet.rows else sheet.header_row
    return summary, first or sheet.header_row, last or last_row, preview


def calculate_table_answer(query: TableQuery, snapshots):
    lines, citations, evidence = [], [], []
    for number, (version, documents) in enumerate(snapshots, start=1):
        path, sheet = _choose_sheet(query, documents)
        summary, first, last, preview = _run_table(query, sheet)
        lines.append(f"{version.label} · {sheet.name}: {summary}. [{number}]")
        sheet_token = sha256(sheet.name.encode()).hexdigest()[:12]
        citations.append({"number": number, **citation(
            version, path, summary, first, last, token=f"table-result-{sheet_token}-{first}-{last}",
            sheet=sheet.name, cell_range=sheet.address(first, last),
        )})
        for row in sheet.rows:
            if row.number in preview:
                evidence.append(citation(
                    version, path, row_text(sheet, row), row.number, row.number,
                    token=f"table-row-{sheet_token}-{row.number}", sheet=sheet.name,
                    cell_range=sheet.address(row.number, row.number),
                ))
    return GroundedAnswer("\n".join(lines), citations), evidence
