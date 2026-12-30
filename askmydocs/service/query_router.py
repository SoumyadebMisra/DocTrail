"""Classify supported table operations and split mixed questions into two retrieval tasks."""

from dataclasses import dataclass
import re

from askmydocs.service.conversations import TABLE_COMMAND, TAG, clause_splits
from askmydocs.service.table_queries import TableQuery, parse_table_question


TABLE_QUERY_HELP = (
    'Name the spreadsheet or sheet and what you want to count, add, or find. '
    'For example, “Count rows in the Returns sheet where Status is Approved.”'
)
_TABLE_REFERENCE = re.compile(r"\b(?:sheet|spreadsheet|worksheet|workbook|table|xlsx|csv)\b", re.IGNORECASE)
_TABLE_OPERATION = re.compile(
    r"\b(?:how many (?:rows|records|entries)|sum of|total (?:amount|cost|value)|"
    r"(?:count|filter)(?: the)? (?:rows|records|entries))\b", re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryRoute:
    document_query: str | None = None
    table_query: TableQuery | None = None
    needs_table_input: bool = False
    table_problem: str | None = None

    @property
    def needs_table(self) -> bool:
        return self.table_query is not None or self.needs_table_input


def _table_or_none(text):
    try:
        return parse_table_question(text)
    except ValueError:
        return None


def _needs_table_input(text):
    return bool(_TABLE_REFERENCE.search(text) and _TABLE_OPERATION.search(text))


def has_table_command(question):
    return bool(TABLE_COMMAND.match(question) or any(
        TABLE_COMMAND.match(left) or TABLE_COMMAND.match(right)
        for left, right in clause_splits(question)
    ))


def route_query(question: str, search_text: str) -> QueryRoute:
    error = None
    table = None
    try:
        table = parse_table_question(question)
        if table is not None and TABLE_COMMAND.match(question):
            return QueryRoute(table_query=table)
    except ValueError as invalid:
        # A valid command may end before a second clause. Try that split before reporting syntax errors.
        error = invalid

    for left, right in clause_splits(question):
        if not left or not right:
            continue
        left_table, right_table = _table_or_none(left), _table_or_none(right)
        left_document = TAG.sub("", left).strip()
        right_document = TAG.sub("", right).strip()
        if left_table and not right_table and right_document and not TABLE_COMMAND.match(right):
            return QueryRoute(right_document, left_table)
        if right_table and not left_table and left_document and not TABLE_COMMAND.match(left):
            return QueryRoute(left_document, right_table)
        if left_table is None and right_table is None and error is None:
            left_needs_table, right_needs_table = _needs_table_input(left), _needs_table_input(right)
            if left_needs_table and not right_needs_table and right_document:
                return QueryRoute(right_document, needs_table_input=True)
            if right_needs_table and not left_needs_table and left_document:
                return QueryRoute(left_document, needs_table_input=True)

    if error is not None:
        raise error
    if table is not None:
        return QueryRoute(table_query=table)
    if _needs_table_input(question):
        return QueryRoute(needs_table_input=True)
    return QueryRoute(document_query=search_text)
