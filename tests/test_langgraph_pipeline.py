import asyncio
from threading import Event
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from askmydocs.service.api import create_app
from askmydocs.service.langgraph_pipeline import LangGraphOrchestrator
from askmydocs.service.pipeline import configured_pipeline
from askmydocs.service.rag import Indexes
from askmydocs.service.snapshots import Catalog, Unavailable, Version, read_archive
from askmydocs.service.table_queries import calculate_table_answer
from tests.orchestration_eval import CASES, fixture_answer, fixture_snapshot
from tests.test_versioned_workspace import FixtureModel, ORIGIN, fixture_tokenizer


class OrchestrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.snapshot = fixture_snapshot()
        self.indexes = Indexes(model=FixtureModel, tokenizer=fixture_tokenizer)
        self.pipeline = configured_pipeline(self.indexes, generate=lambda: fixture_answer)
        self.version = Version("example:v1", 1, "")

    async def ask(self, engine, question, *, load_snapshot=None):
        return await engine.run(
            self.pipeline, versions=[self.version], load_snapshot=load_snapshot or (lambda _: read_archive(self.snapshot)),
            question=question, search_text=question, history=[], compare=False,
        )

    async def test_routes_preserve_results_and_citation_locations(self):
        graph = LangGraphOrchestrator(retrieve=self.indexes.retrieve)
        for name, question, expected in CASES:
            with self.subTest(route=name):
                result = await self.ask(graph, question)
                self.assertEqual(tuple(item["path"] for item in result.answer.citations), expected)
                self.assertTrue(all(item["version_id"] == self.version.id for item in result.answer.citations))

    async def test_mixed_branches_overlap_and_answer_is_assembled_once(self):
        document_started = Event()
        table_started = Event()
        read_snapshot = Mock(side_effect=lambda _: read_archive(self.snapshot))

        async def retrieve(*args, **kwargs):
            document_started.set()
            self.assertTrue(await asyncio.to_thread(table_started.wait, 3), "SQLite branch did not overlap retrieval")
            return await self.indexes.retrieve(*args, **kwargs)

        def calculate(query, snapshots):
            table_started.set()
            self.assertTrue(document_started.wait(3), "Document branch did not overlap SQLite")
            return calculate_table_answer(query, snapshots)

        generate = Mock(side_effect=fixture_answer)
        self.pipeline = configured_pipeline(self.indexes, generate=lambda: generate)
        graph = LangGraphOrchestrator(retrieve=retrieve, calculate=calculate)
        result = await asyncio.wait_for(self.ask(graph, CASES[-1][1], load_snapshot=read_snapshot), timeout=6)
        read_snapshot.assert_called_once_with(self.version)
        generate.assert_called_once()
        self.assertEqual(len(result.answer.citations), 2)

    async def test_unavailable_snapshot_stops_both_branches(self):
        retrieve = Mock()
        calculate = Mock()
        graph = LangGraphOrchestrator(retrieve=retrieve, calculate=calculate)
        load = Mock(side_effect=Unavailable("Snapshot expired.", self.version.id))
        with self.assertRaises(Unavailable) as error:
            await self.ask(graph, CASES[-1][1], load_snapshot=load)
        self.assertEqual(error.exception.snapshot_id, self.version.id)
        retrieve.assert_not_called()
        calculate.assert_not_called()


class GraphApiTests(unittest.TestCase):
    def test_workspace_api_uses_langgraph(self):
        generate = Mock(side_effect=fixture_answer)
        indexes = Indexes(model=FixtureModel, tokenizer=fixture_tokenizer)
        app = create_app(catalog=Catalog(), origin=ORIGIN, oidc=False, serve_ui=False,
                         indexes=indexes, generate=lambda: generate)
        with TestClient(app, headers={"Origin": ORIGIN}) as client:
            client.post("/api/session/guest").raise_for_status()
            project = client.post("/api/projects?name=Graph", content=fixture_snapshot()).raise_for_status().json()["id"]
            question = "@v1 " + CASES[-1][1]
            turn = client.post(f"/api/projects/{project}/conversation/query", json={
                "question": question,
            }).raise_for_status().json()["turn"]
            generate.assert_called_once()
            self.assertEqual([item["path"] for item in turn["citations"]], ["orders.xlsx", "returns.md"])
            self.assertTrue(all(item["version_id"] == f"{project}:v1" for item in turn["citations"]))
