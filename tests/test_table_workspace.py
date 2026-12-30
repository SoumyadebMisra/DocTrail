import base64
from datetime import date
from io import BytesIO
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from fastapi import Request, Response
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

from askmydocs.auth import Actor
from askmydocs.service.api import create_app
from askmydocs.service.comparison import file_changes
from askmydocs.service.identity import Session
from askmydocs.service.rag import Indexes
from askmydocs.service.snapshots import Catalog, Version, archive_documents, file_id, read_archive
from askmydocs.tables import UNAVAILABLE_FORMULA, read_tables, table_preview
from tests.test_versioned_workspace import CopiedStore, FixtureModel, ORIGIN, fixture_tokenizer


def workbook_bytes(amount=49.50):
    workbook = Workbook()
    returns = workbook.active
    returns.title = "Returns"
    returns.append(["Order ID", "Received date", "Amount", "Status"])
    returns.append(["00123", date(2026, 3, 7), amount, "Approved"])
    returns.append([None])
    returns.append(["00124", date(2026, 3, 21), 0.1, "Approved"])
    returns.append(["00125", date(2026, 4, 1), 0.2, "Approved"])
    returns.append(["00126", date(2026, 4, 2), "=1+2", "Pending"])
    inventory = workbook.create_sheet("Inventory")
    inventory.append(["Item", "Quantity"])
    inventory.append(["Packaging", 15])
    data = BytesIO()
    workbook.save(data)
    workbook.close()
    return data.getvalue()


class TableTests(unittest.TestCase):
    def test_preserves_workbook_values_and_csv_coordinates(self):
        source = workbook_bytes()
        data = archive_documents({"orders.xlsx": source, "codes.csv": b"Code,Name\r\n001,One\r\n"})
        documents = read_archive(data)
        self.assertEqual(documents["orders.xlsx"], source)
        self.assertEqual(documents["codes.csv"], b"Code,Name\r\n001,One\r\n")
        returns, inventory = read_tables(source, "orders.xlsx")
        self.assertEqual((returns.name, inventory.name), ("Returns", "Inventory"))
        self.assertEqual(returns.rows[0].values[0], "00123")
        self.assertEqual(returns.rows[0].values[2], 49.5)
        self.assertEqual(returns.rows[1].number, 4)
        self.assertIs(returns.rows[-1].values[2], UNAVAILABLE_FORMULA)
        preview = table_preview(source, "orders.xlsx", "Returns", 4)
        self.assertEqual(preview["rows"][1], {"number": 3, "cells": []})
        self.assertEqual(preview["rows"][-1]["cells"][2], "Formula result unavailable")
        csv = read_tables(b'Code,Name\n007,"Two\nlines"\n\n008,Other', "codes.csv")[0]
        self.assertEqual([(r.number, r.values[0]) for r in csv.rows], [(2, "007"), (4, "008")])

    def test_cached_workbook_uses_file_bytes_and_skips_large_inputs(self):
        original = workbook_bytes(12.34)
        changed = workbook_bytes(56.78)
        path = "cached.xlsx"
        with patch("askmydocs.tables.load_workbook", wraps=load_workbook) as load:
            rows = read_tables(original, path)
            self.assertIs(rows, read_tables(bytes(bytearray(original)), path))
            self.assertEqual(load.call_count, 2)
            newer = read_tables(changed, path)
            self.assertEqual(newer[0].rows[0].values[2], 56.78)
            self.assertEqual(load.call_count, 4)

            with patch("askmydocs.tables.MAX_CACHED_WORKBOOK_BYTES", 1):
                self.assertEqual(read_tables(original, path), rows)
                self.assertEqual(read_tables(original, path), rows)
            self.assertEqual(load.call_count, 8)

    def test_changes_identify_saved_sheet_and_cell_addresses(self):
        changes = file_changes({"orders.xlsx": workbook_bytes()}, {"orders.xlsx": workbook_bytes(60)},
                               Version("one:v1", 1, ""), Version("one:v2", 2, ""))
        change = changes[0]["hunks"][0]
        self.assertEqual(changes[0]["kind"], "modified")
        self.assertEqual(change["earlier"]["cell_range"], "A2:D2")
        self.assertEqual(change["later"]["version_id"], "one:v2")
        self.assertEqual(change["later"]["sheet"], "Returns")
        self.assertIn("60", change["after"])


class TableWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.answer = Mock(return_value="Order 00123 was approved. [Source 1]")
        indexes = Indexes(model=FixtureModel, tokenizer=fixture_tokenizer)
        app = create_app(catalog=Catalog(), origin=ORIGIN, oidc=False, serve_ui=False,
                         indexes=indexes, generate=lambda: self.answer)
        self.client = self.enterContext(TestClient(app, headers={"Origin": ORIGIN}))
        self.client.post("/api/session/guest").raise_for_status()
        data = archive_documents({"orders.xlsx": workbook_bytes(), "inventory.csv": b"Code,Quantity\n001,10\n002,20\n",
                                  "policy.md": "The warehouse policy applies."})
        project = self.client.post("/api/projects?name=Tables", content=data).raise_for_status().json()
        self.project = f"/api/projects/{project['id']}"

    def ask(self, question):
        return self.client.post(self.project + "/conversation/query", json={"question": "@v1 " + question})

    def test_hybrid_lookup_cites_the_source_sheet_and_preview_rows(self):
        turn = self.ask("What is the return status of order 00123?").raise_for_status().json()["turn"]
        citation = turn["citations"][0]
        self.assertEqual((citation["path"], citation["sheet"], citation["cell_range"]),
                         ("orders.xlsx", "Returns", "A2:D6"))
        self.assertIn("Returns!A2:D6", self.answer.call_args.args[0])
        base = self.project + f"/versions/{citation['version_id']}/files/{citation['file_id']}"
        preview = self.client.get(base, params={"sheet": citation["sheet"], "row": 2}).raise_for_status().json()["table"]
        self.assertEqual(preview["rows"][0]["cells"], ["00123", "2026-03-07T00:00:00", "49.5", "Approved"])
        other = self.client.get(base, params={"sheet": "Inventory"}).raise_for_status().json()["table"]
        self.assertEqual(other["rows"][0]["cells"][1], "15")

    def test_exact_filters_count_and_decimal_sum_without_llm(self):
        count = self.ask("How many returns did we receive in March?").raise_for_status().json()["turn"]
        self.assertIn("2 matching rows in March", count["answer"])
        self.assertEqual(count["citations"][0]["cell_range"], "A2:D4")
        total = self.ask('/table sum "Amount" in "orders.xlsx" sheet "Returns" where "Status" = "Approved"'
                         ).raise_for_status().json()["turn"]
        self.assertIn("Sum of Amount: 49.8 across 3 matching rows", total["answer"])
        filtered = self.ask('/table filter in "inventory.csv" where "Code" = "001"'
                            ).raise_for_status().json()["turn"]
        self.assertIn("1 matching row", filtered["answer"])
        self.assertEqual(filtered["evidence"][0]["cell_range"], "A2:B2")
        self.assertIn('Code: "001"', filtered["evidence"][0]["text"])
        self.assertNotIn("tokens", total)
        self.answer.assert_not_called()

    def test_empty_filters_and_uncached_formula_totals_have_clear_results(self):
        empty = self.ask('/table count in "inventory.csv" where "Code" = "999"').raise_for_status().json()["turn"]
        self.assertIn("0 matching rows", empty["answer"])
        self.assertEqual(empty["citations"][0]["cell_range"], "A1:B3")
        invalid = self.ask('/table sum "Amount" in "orders.xlsx" sheet "Returns"')
        self.assertEqual(invalid.status_code, 400)
        self.assertIn("unavailable", invalid.json()["detail"])
        self.answer.assert_not_called()

    @patch("askmydocs.service.query_api.consume")
    def test_plain_language_count_sum_and_exact_identifier(self, _consume):
        questions = (
            ("How many rows are in the Returns sheet?", "4 matching rows", "Returns"),
            ("Count approved returns received in March 2026.", "2 matching rows in March 2026", "Returns"),
            ("Add up the amounts for approved returns.", "Sum of Amount: 49.8", "Returns"),
            ("Show the Returns row with Order ID 00123.", "1 matching row", "Returns"),
            ('Count rows in "inventory.csv".', "2 matching rows", "CSV"),
            ('Count rows in the "Returns" sheet in "orders.xlsx".', "4 matching rows", "Returns"),
        )
        for question, expected, sheet in questions:
            with self.subTest(question=question):
                turn = self.ask(question).raise_for_status().json()["turn"]
                self.assertIn(expected, turn["answer"])
                self.assertEqual(turn["citations"][0]["sheet"], sheet)
                if "Order ID" in question:
                    self.assertIn('Order ID: "00123"', turn["evidence"][0]["text"])
        self.answer.assert_not_called()

    @patch("askmydocs.service.query_api.consume")
    def test_ambiguous_and_unsupported_table_questions_ask_in_chat(self, _consume):
        questions = (
            ("Count the rows in the spreadsheet.", "Which spreadsheet and sheet"),
            ("What's the total in the Returns sheet?", "Which column"),
            ('Count rows in the "missing.xlsx" workbook.', "couldn’t find that spreadsheet"),
            ("Count Returns rows where Status != Approved.", "filter by exact values"),
            ("Show Returns with an Amount greater than 20.", "filter by exact values"),
            ("Count approved or pending returns.", "filter by exact values"),
            ("Count approved returns in March 2026 with a manager signature.", "Which rows"),
        )
        for question, message in questions:
            with self.subTest(question=question):
                turn = self.ask(question).raise_for_status().json()["turn"]
                self.assertEqual(turn["warning"], "table_clarification")
                self.assertEqual(turn["citations"], [])
                self.assertIn(message, turn["answer"])
        self.answer.assert_not_called()

    def test_quoted_filename_and_sheet_do_not_choose_a_different_version(self):
        data = archive_documents({"inventory @v9.csv": b"Code,Quantity\n001,7\n"})
        project = self.client.post("/api/projects?name=Quoted", content=data).raise_for_status().json()["id"]
        turn = self.client.post(f"/api/projects/{project}/conversation/query", json={
            "question": '@v1 Count rows in "inventory @v9.csv".',
        }).raise_for_status().json()["turn"]
        self.assertIn("1 matching row", turn["answer"])
        self.assertEqual(turn["citations"][0]["path"], "inventory @v9.csv")

    def test_full_table_count_and_preview_pagination(self):
        rows = "Order ID,Status\n" + "".join(f"{number:03},Processed\n" for number in range(120))
        data = archive_documents({"batch.csv": rows})
        project = self.client.post("/api/projects?name=Batch", content=data).raise_for_status().json()["id"]
        path = f"/api/projects/{project}"
        query = '@v1 /table count in "batch.csv" where "Status" = "Processed"'
        turn = self.client.post(path + "/conversation/query", json={"question": query}).raise_for_status().json()["turn"]
        self.assertIn("120 matching rows", turn["answer"])
        cite = turn["citations"][0]
        preview = self.client.get(f'{path}/versions/{cite["version_id"]}/files/{cite["file_id"]}',
                                  params={"sheet": "CSV", "row": 100}).raise_for_status().json()["table"]
        self.assertEqual(preview["first_row"], 52)
        self.assertEqual(preview["rows"][48], {"number": 100, "cells": ["098", "Processed"]})
        self.assertEqual(preview["next"], 102)

    def test_broken_workbook_is_rejected_on_import(self):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("bad.xlsx", "This is not an Excel workbook.")
        result = self.client.post("/api/projects?name=Bad", content=data.getvalue())
        self.assertEqual(result.status_code, 400)
        self.assertIn("readable .xlsx", result.json()["detail"])


class SavedTableTests(unittest.TestCase):
    def test_replacement_preserves_old_excel_preview_and_aggregates(self):
        from time import time

        store = CopiedStore()
        store.add("table", {"orders.xlsx": workbook_bytes()})
        app = create_app(catalog=Catalog(store), origin=ORIGIN, oidc=False, serve_ui=False,
                         indexes=Indexes(model=FixtureModel, tokenizer=fixture_tokenizer))

        @app.get("/fixture")
        def establish(_request: Request, response: Response):
            sessions = app.state.workspace_sessions
            sessions.items["owner"] = Session(Actor("owner", True), time() + 60)
            response.set_cookie(sessions.cookie, "owner")

        with TestClient(app, headers={"Origin": ORIGIN}) as client:
            client.get("/fixture")
            path = "/api/projects/table"
            version = client.post(path + "/files/update", json={
                "operation": "replace", "expected_revision": 1, "path": "orders.xlsx",
                "file_base64": base64.b64encode(workbook_bytes(60)).decode("ascii"),
            }).raise_for_status().json()
            self.assertEqual(version["version"]["label"], "v2")
            for number, amount in ((1, "49.5"), (2, "60")):
                preview = client.get(f"{path}/versions/table:v{number}/files/{file_id('orders.xlsx')}").json()["table"]
                self.assertEqual(preview["rows"][0]["cells"][2], amount)
                question = f'@v{number} /table sum "Amount" in "orders.xlsx" sheet "Returns" where "Order ID" = "00123"'
                result = client.post(path + "/conversation/query", json={"question": question}).raise_for_status().json()["turn"]
                self.assertIn(f"Sum of Amount: {amount}", result["answer"])
                self.assertEqual(result["citations"][0]["version_id"], f"table:v{number}")
