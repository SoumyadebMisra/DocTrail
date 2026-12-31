import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from askmydocs.service.api import create_app
from askmydocs.service.conversations import resolve
from askmydocs.service.query_router import route_query
from askmydocs.service.rag import Indexes
from askmydocs.service.snapshots import Catalog, Version, archive_documents
from askmydocs.token_budget import estimate_tokens, pack_prompt
from tests.test_table_workspace import workbook_bytes
from tests.test_versioned_workspace import FixtureModel, ORIGIN, fixture_tokenizer


class QueryRouterTests(unittest.TestCase):
    def test_routes_document_and_structured_queries_independently(self):
        policy = route_query("What does the policy say about international returns?", "policy query")
        self.assertEqual(policy.document_query, "policy query")
        self.assertIsNone(policy.table_query)
        table = route_query("How many returns were received in March 2026?", "not used")
        self.assertIsNone(table.document_query)
        self.assertEqual((table.table_query.subject, table.table_query.month), ("returns", "2026-03"))
        days = route_query("How many days do I have to return an order?", "deadline")
        self.assertEqual(days.document_query, "deadline")
        self.assertIsNone(days.table_query)

    def test_routes_both_clause_orders_and_explicit_commands(self):
        for question in (
            "@v1 How many returns did we receive in March 2026, and what is the return policy?",
            "@v1 What is the return policy? How many returns did we receive in March 2026?",
            '@v1 /table count in "orders.xlsx" sheet "Returns"; what is the return policy?',
            '@v1 What is the return policy? /table count in "orders.xlsx" sheet "Returns"',
        ):
            with self.subTest(question):
                route = route_query(question, "not used")
                self.assertEqual(route.table_query.operation, "count")
                self.assertIn("return policy", route.document_query)
                self.assertNotIn("March", route.document_query)

    def test_quotes_are_preserved_and_cannot_override_snapshot_scope(self):
        query = '@v1 /table count in "orders @v9; what about this.xlsx" where "Status" = "A and how B"'
        versions = [Version("one:v1", 1, ""), Version("one:v2", 2, "")]
        simple = route_query(query, "not used")
        self.assertEqual(simple.table_query.path, "orders @v9; what about this.xlsx")
        self.assertIsNone(simple.document_query)
        self.assertEqual(resolve(query, versions).ids, ("one:v1",))
        mixed = query + "; compare the policy with @v2"
        self.assertEqual(resolve(mixed, versions).ids, ("one:v1", "one:v2"))
        self.assertTrue(resolve(mixed, versions).comparison)

    def test_unresolved_table_math_requires_explicit_operands(self):
        standalone = route_query("What is the total amount in the spreadsheet?", "not used")
        self.assertTrue(standalone.needs_table_input)
        self.assertIsNone(standalone.document_query)
        mixed = route_query("What is the total amount in the spreadsheet, and what is the return policy?", "not used")
        self.assertTrue(mixed.needs_table_input)
        self.assertEqual(mixed.document_query, "what is the return policy?")

    def test_prompt_budget_keeps_one_source_from_each_branch(self):
        def evidence(key, text, kind):
            return {"id": key, "text": text, "path": "source", "version_label": "v1",
                    "evidence_kind": kind}

        table = evidence("sql", "2 matching rows", "table_result")
        oversized = evidence("long", "long passage " * 1_000, "document")
        short = evidence("short", "Returns are allowed within 30 days.", "document")
        packed = pack_prompt("How many returns, and what is the policy?", [table, oversized, short], [], None, 1_200)
        self.assertEqual([item["id"] for item in packed.labels.values()], ["sql", "short"])
        self.assertLessEqual(estimate_tokens(packed.text), 1_200)


class MixedRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.generate = Mock(return_value=(
            "There were 2 returns in March 2026 [Source 1]. Orders can be returned within 30 days. [Source 2]"
        ))
        self.indexes = Indexes(model=FixtureModel, tokenizer=fixture_tokenizer)
        app = create_app(catalog=Catalog(), origin=ORIGIN, oidc=False, serve_ui=False,
                         indexes=self.indexes, generate=lambda: self.generate)
        self.client = self.enterContext(TestClient(app, headers={"Origin": ORIGIN}))
        self.client.post("/api/session/guest").raise_for_status()
        self.project = self.import_project({
            "orders.xlsx": workbook_bytes(), "returns.md": "# Policy\nOrders can be returned within 30 days.",
        })

    def import_project(self, documents):
        upload = archive_documents(documents)
        result = self.client.post("/api/projects?name=Mixed", content=upload).raise_for_status().json()
        return result["id"]

    def ask(self, question, project=None):
        path = f"/api/projects/{project or self.project}/conversation/query"
        return self.client.post(path, json={"question": "@v1 " + question}).raise_for_status().json()["turn"]

    def test_hybrid_and_sqlite_combine_in_one_model_call(self):
        turn = self.ask("How many returns did we receive in March 2026, and what is the return policy?")
        self.generate.assert_called_once()
        prompt = self.generate.call_args.args[0]
        self.assertIn("Computed table result\n2 matching rows in March 2026", prompt)
        self.assertIn("Orders can be returned within 30 days.", prompt)
        refs = {item["path"]: item for item in turn["citations"]}
        self.assertEqual(set(refs), {"orders.xlsx", "returns.md"})
        self.assertEqual((refs["orders.xlsx"]["sheet"], refs["orders.xlsx"]["cell_range"]), ("Returns", "A2:D4"))
        self.assertTrue(all(ref["version_id"] == f"{self.project}:v1" for ref in refs.values()))
        self.assertEqual([item["path"] for item in turn["evidence"]], ["orders.xlsx", "returns.md"])
        self.assertIn("2 returns", turn["answer"])

    def test_missing_table_runs_only_the_document_question_through_generation(self):
        self.generate.return_value = "Orders can be returned within 30 days. [Source 1]"
        turn = self.ask("How many claims did we receive in March, and what is the return policy?")
        self.generate.assert_called_once()
        prompt = self.generate.call_args.args[0]
        self.assertNotIn("How many claims", prompt)
        self.assertIn("Exact table result unavailable.", turn["answer"])
        self.assertEqual([item["path"] for item in turn["citations"]], ["returns.md"])

    def test_missing_document_serves_the_cited_exact_result(self):
        project = self.import_project({"orders.xlsx": workbook_bytes()})
        turn = self.ask("How many returns did we receive in March, and what is the return policy?", project)
        self.generate.assert_not_called()
        self.assertIn("2 matching rows", turn["answer"])
        self.assertIn("couldn't find a document passage", turn["answer"])
        self.assertEqual([item["path"] for item in turn["citations"]], ["orders.xlsx"])

    def test_generated_mixed_answer_without_both_citations_falls_back(self):
        self.generate.return_value = "There were 20 returns. [Source 1]"
        turn = self.ask("How many returns did we receive in March, and what is the return policy?")
        self.assertIn("2 matching rows", turn["answer"])
        self.assertNotIn("20 returns", turn["answer"])
        self.assertEqual([item["path"] for item in turn["citations"]], ["orders.xlsx"])
        self.assertEqual([item["path"] for item in turn["evidence"]], ["orders.xlsx", "returns.md"])


class ConversationSearchTests(unittest.TestCase):
    def test_topic_switch_and_follow_up(self):
        from askmydocs.service.conversations import document_search_text

        history = [{"question": "Do you offer a warranty?"}, {"question": "@v2 What are your return rules?"}]
        self.assertEqual(document_search_text("@v1 Who collects German import duties?", history),
                         "Who collects German import duties?")
        self.assertEqual(document_search_text("Does that apply to overseas orders?", history),
                         "Does that apply to overseas orders?\nEarlier topics: What are your return rules?")


class NaturalTableReferenceTests(unittest.TestCase):
    def test_reject_missing_sheet_and_distinguish_punctuated_skus(self):
        from askmydocs.service.natural_table import route_natural_table
        from askmydocs.service.snapshots import Version

        docs = {"stock.csv": b"SKU,Status\nABC/123,Paid\nXYZ,Pending\n"}
        snapshots = [(Version("stock:v1", 1, ""), docs)]
        for question in ('Find SKU "ABC-123" in stock.csv', "Count rows in the Paid sheet"):
            with self.subTest(question=question):
                route = route_natural_table(question, route_query(question, question), snapshots)
                self.assertTrue(route.needs_table_input)
                self.assertIsNone(route.table_query)

        question = 'Find SKU "ABC/123" in stock.csv'
        route = route_natural_table(question, route_query(question, question), snapshots)
        self.assertEqual(route.table_query.filters[0].value, "ABC/123")
