"""Read bounded workbook and CSV tables with original row locations."""

import csv
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date, datetime, time
from functools import lru_cache
from io import BytesIO, StringIO
import json
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from defusedxml.common import DefusedXmlException
from openpyxl import load_workbook
from openpyxl.utils.cell import get_column_letter
from openpyxl.utils.exceptions import InvalidFileException

TABLE_EXTENSIONS = (".xlsx", ".csv")
MAX_ROWS = 5_000
MAX_COLUMNS = 40
MAX_SHEETS = 12
MAX_CELLS = 30_000
MAX_WORKBOOK_EXPANDED = 12 * 1024 * 1024
MAX_CACHED_WORKBOOK_BYTES = 256 * 1024
MAX_TABLE_TEXT = 2 * 1024 * 1024
PREVIEW_ROWS = 50
ROWS_PER_PASSAGE = 5
PASSAGE_CHARS = 1_000
UNAVAILABLE_FORMULA = object()


@dataclass(frozen=True)
class TableRow:
    number: int
    values: tuple


@dataclass(frozen=True)
class Sheet:
    name: str
    header_row: int
    columns: tuple[str, ...]
    rows: tuple[TableRow, ...]

    def address(self, first: int, last: int) -> str:
        return f"A{first}:{get_column_letter(len(self.columns))}{last}"


def is_table(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in TABLE_EXTENSIONS


def cell_text(value) -> str:
    if value is None:
        return ""
    if value is UNAVAILABLE_FORMULA:
        return "Formula result unavailable"
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    return str(value)


def _sheet(name, rows, path, budget):
    columns = ()
    records = []
    header = 0
    for number, cells in enumerate(rows, start=1):
        if number > MAX_ROWS:
            raise ValueError(f"{path} exceeds the {MAX_ROWS:,}-row limit on sheet {name!r}.")
        values = tuple(cells)
        used = max((index for index, value in enumerate(values, start=1)
                    if value is not None and value != ""), default=0)
        if used == 0:
            continue
        if used > MAX_COLUMNS:
            raise ValueError(f"{path} exceeds the {MAX_COLUMNS}-column limit on sheet {name!r}.")
        if not columns:
            columns = tuple(cell_text(value).strip() for value in values[:used])
            if not all(columns) or len(set(column.casefold() for column in columns)) != len(columns):
                raise ValueError(f"Use one row of distinct, nonblank column names at the top of {path}, sheet {name!r}.")
            header = number
        else:
            if used > len(columns):
                raise ValueError(f"{path}, sheet {name!r} has data under a missing column header on row {number}.")
            cells_in_row = values[:len(columns)]
            records.append(TableRow(number, cells_in_row + (None,) * (len(columns) - len(cells_in_row))))
        budget[0] += used
        budget[1] += sum(len(cell_text(value).encode("utf-8")) for value in values[:used])
        if budget[0] > MAX_CELLS or budget[1] > MAX_TABLE_TEXT:
            raise ValueError(f"{path} has too much table data. Split it into smaller files.")
    return Sheet(name, header, columns, tuple(records)) if columns else None


def _workbook_rows(values, formulas):
    # Worksheet dimensions are hints and can be wrong. Inspect the actual rows.
    values.reset_dimensions()
    formulas.reset_dimensions()
    for cached, raw in zip(values.iter_rows(), formulas.iter_rows(), strict=True):
        yield tuple(
            UNAVAILABLE_FORMULA if result.value is None and original.data_type == "f" else result.value
            for result, original in zip(cached, raw, strict=True)
        )


def read_tables(content: bytes, path: str) -> tuple[Sheet, ...]:
    if PurePosixPath(path).suffix.lower() == ".csv":
        try:
            csv_text = content.decode("utf-8-sig")
            sheet = _sheet("CSV", csv.reader(StringIO(csv_text, newline=""), strict=True), path, [0, 0])
        except (UnicodeDecodeError, csv.Error) as error:
            raise ValueError(f"Upload {path} as a readable, comma-delimited UTF-8 CSV.") from error
        if sheet is None:
            raise ValueError(f"{path} has no table headers.")
        return (sheet,)

    if len(content) <= MAX_CACHED_WORKBOOK_BYTES:
        return _cached_workbook(content, path)
    return _read_workbook(content, path)


def _read_workbook(content, path):
    budget = [0, 0]
    try:
        with ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > 1_000 or sum(member.file_size for member in members) > MAX_WORKBOOK_EXPANDED:
                raise ValueError(f"{path} exceeds the expanded Excel workbook size limit.")
            if any(member.flag_bits & 1 for member in members):
                raise ValueError(f"Upload an unencrypted Excel workbook for {path}.")
        with ExitStack() as stack:
            values = load_workbook(BytesIO(content), read_only=True, data_only=True, keep_links=False)
            stack.callback(values.close)
            if len(values.worksheets) > MAX_SHEETS:
                raise ValueError(f"{path} exceeds the {MAX_SHEETS}-sheet limit.")
            formulas = load_workbook(BytesIO(content), read_only=True, keep_links=False)
            stack.callback(formulas.close)
            sheets = []
            for worksheet in values.worksheets:
                sheet = _sheet(worksheet.title, _workbook_rows(worksheet, formulas[worksheet.title]), path, budget)
                if sheet is not None:
                    sheets.append(sheet)
    except (BadZipFile, InvalidFileException, DefusedXmlException, KeyError, OSError, SyntaxError, IndexError, TypeError) as error:
        raise ValueError(f"Upload {path} as a readable .xlsx workbook.") from error
    if not sheets:
        raise ValueError(f"{path} has no table headers.")
    return tuple(sheets)


# Immutable rows can be reused by later filters over identical, already-authorized bytes.
_cached_workbook = lru_cache(maxsize=4)(_read_workbook)


def row_text(sheet: Sheet, row: TableRow) -> str:
    fields = (f"{column}: {json.dumps(cell_text(value), ensure_ascii=False)}"
              for column, value in zip(sheet.columns, row.values, strict=True) if value is not None and value != "")
    return f"Row {row.number} | " + " | ".join(fields)


def table_passages(content: bytes, path: str):
    for sheet in read_tables(content, path):
        pending = []
        prefix = f"Sheet {sheet.name}\nColumns: {', '.join(sheet.columns)}"
        size = len(prefix)
        for row in sheet.rows:
            line = row_text(sheet, row)
            if pending and (len(pending) == ROWS_PER_PASSAGE or size + len(line) > PASSAGE_CHARS):
                yield _passage(sheet, prefix, pending)
                pending, size = [], len(prefix)
            pending.append((row.number, line))
            size += len(line) + 1
        if pending:
            yield _passage(sheet, prefix, pending)
        elif not sheet.rows:
            yield _passage(sheet, prefix, [(sheet.header_row, "This sheet has headers and no data rows.")])


def _passage(sheet, prefix, rows):
    first, last = rows[0][0], rows[-1][0]
    return {"text": "\n".join((prefix, *(line for _, line in rows))), "sheet": sheet.name,
            "cell_range": sheet.address(first, last), "start_line": first, "end_line": last}


def table_preview(content: bytes, path: str, sheet: str | None, row: int) -> dict:
    sheets = read_tables(content, path)
    active = next((item for item in sheets if item.name == sheet), None) if sheet is not None else sheets[0]
    if active is None:
        raise ValueError("Choose a sheet in this saved file.")
    end = active.rows[-1].number if active.rows else active.header_row
    anchor = min(max(row, active.header_row + 1), end)
    first = max(active.header_row + 1, anchor - (anchor - active.header_row - 1) % PREVIEW_ROWS)
    last = min(end, first + PREVIEW_ROWS - 1)
    by_row = {item.number: item.values for item in active.rows if first <= item.number <= last}
    return {"sheets": [item.name for item in sheets], "sheet": active.name,
            "header_row": active.header_row, "columns": active.columns, "first_row": first,
            "rows": [{"number": number, "cells": [cell_text(value) for value in by_row.get(number, ())]}
                     for number in range(first, last + 1)],
            "previous": first - PREVIEW_ROWS if first > active.header_row + 1 else None,
            "next": last + 1 if last < end else None}
