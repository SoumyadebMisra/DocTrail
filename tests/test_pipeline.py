from os import environ
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from askmydocs.answering import build_prompt
from askmydocs.ingestion import snapshot_passages
from askmydocs.lexical import lexical_rank
from askmydocs.service.api import create_app
from askmydocs.service.conversations import Conversation
from askmydocs.service.langgraph_pipeline import LangGraphOrchestrator
from askmydocs.service.pipeline import configured_pipeline
from askmydocs.service.rag import IndexProfile, Indexes, hybrid_search
from askmydocs.service.snapshots import Catalog, Version, archive_documents
from askmydocs.token_budget import pack_prompt
from tests.test_pdf_workspace import fixture_pdf
from tests.test_versioned_workspace import FixtureModel, fixture_tokenizer

ORIGIN = "http://testserver"


class PipelineTests(TestCase):
    def setUp(self):
        self.generate = Mock(return_value="Returns within 30 days. [Source 1]")
        self.loader = Mock(side_effect=snapshot_passages)
        self.prompt = Mock(side_effect=lambda *args, **kwargs: "Custom prompt\n" + build_prompt(*args, **kwargs))
        self.context = Mock(side_effect=pack_prompt)
        self.fused = Mock(side_effect=hybrid_search)
        self.indexes = Indexes(model=FixtureModel, tokenizer=fixture_tokenizer, load_passages=self.loader,
                               fused_search=self.fused)
        self.pipeline = configured_pipeline(self.indexes, generate=lambda: self.generate)
        orchestrator = LangGraphOrchestrator(retrieve=self.indexes.retrieve, context_builder=self.context,
                                       prompt_builder=self.prompt)
        app = create_app(catalog=Catalog(), origin=ORIGIN, oidc=False, serve_ui=False,
                         indexes=self.indexes, pipeline=self.pipeline, orchestrator=orchestrator)
        self.client = self.enterContext(TestClient(app, headers={"Origin": ORIGIN}))
        self.client.post("/api/session/guest").raise_for_status()
        data = archive_documents({"returns.md": "Returns within 30 days.\n", "shipping.txt": "Parcel tracking."})
        project = self.client.post("/api/projects?name=Policies", content=data).raise_for_status().json()["id"]
        self.path = f"/api/projects/{project}/conversation"
        self.index_path = f"/api/projects/{project}/versions/{project}:v1/index"

    def test_mixed_snapshot_uses_the_right_chunker_and_preserves_locations(self):
        text = " ".join(["returns"] * 224) + "\n" + " ".join(["deadline"] * 96)
        chunks = self.pipeline.index.load_chunks({
            "policies.md": text, "policies.txt": text, "manual.pdf": fixture_pdf("International returns policy."),
        })
        for path in ("policies.md", "policies.txt"):
            first, second = [chunk for chunk in chunks if chunk["source"] == path]
            self.assertEqual(len(first["text"].split()), 256)
            self.assertEqual(len(second["text"].split()), 96)
            self.assertEqual(first["text"].split()[-32:], second["text"].split()[:32])
            self.assertEqual((first["start_line"], first["end_line"]), (1, 2))
            self.assertEqual((second["start_line"], second["end_line"]), (2, 2))

        pdf = [chunk for chunk in chunks if chunk["source"] == "manual.pdf"]
        self.assertGreater(len(pdf), 2)
        self.assertEqual(pdf[0]["page"], 1)
        self.assertTrue(all(0 < len(chunk["text"].split()) <= 100 for chunk in pdf))
        self.assertTrue(all(chunk["page"] == 2 for chunk in pdf[1:]))

    def test_text_only_queries_use_hybrid_cache_and_injected_answer_stages(self):
        body = {"question": "@v1 What is the returns policy?"}
        first = self.client.post(self.path + "/query", json=body).raise_for_status().json()["turn"]
        second = self.client.post(self.path + "/query", json=body).raise_for_status().json()["turn"]
        self.assertNotIn("pipeline", first)
        self.assertTrue(first["citations"])
        self.assertTrue(self.generate.call_args.args[0].startswith("Custom prompt"))
        self.assertEqual(first["citations"][0]["id"], second["citations"][0]["id"])
        self.assertEqual(self.context.call_count, 2)
        self.assertEqual(self.loader.call_count, 1)
        self.assertEqual(self.fused.call_count, 2)
        snapshot = next(iter(self.indexes.collections.values()))
        self.assertEqual(lexical_rank(snapshot.lexical, "parcel"), ["shipping.txt#0"])
        self.assertRegex(first["citations"][0]["id"], r":passage-[0-9a-f]{12}-0$")

    def test_backend_pipeline_is_not_discoverable_or_overridden_by_client(self):
        self.assertEqual(self.client.get("/api/pipeline-options").status_code, 404)
        request = {"question": "@v1 What is the returns policy?", "pipeline": {"answer_model": "another"}}
        self.assertEqual(self.client.post(self.path + "/query", json=request).status_code, 422)
        self.loader.assert_not_called()

        picker = self.client.post(self.path + "/query", json={"question": "When are returns due?"}).raise_for_status().json()
        self.assertEqual(picker["kind"], "selection")
        self.assertNotIn("pipeline", picker)
        turn = self.client.post(self.path + "/pending/" + picker["pending_id"], json={
            "version_ids": picker["selected"],
        }).raise_for_status().json()["turn"]
        self.assertNotIn("pipeline", turn)
        self.generate.assert_called_once()

    @patch.dict(environ, {"ASK_DOCS_RATE_GUEST_INDEX_MINUTE": "3"})
    def test_retry_rebuilds_the_server_profile(self):
        self.indexes.model = Mock(side_effect=RuntimeError("embedding offline"))
        self.assertEqual(self.client.post(self.index_path).status_code, 503)
        self.assertEqual(self.client.get(self.index_path).json(), {"status": "failed"})
        self.indexes.model = FixtureModel
        self.client.post(self.index_path).raise_for_status()
        self.assertEqual(self.client.get(self.index_path).json(), {"status": "ready"})
        self.client.post(self.path + "/query", json={"question": "@v1 Returns?"}).raise_for_status()
        self.assertEqual(self.loader.call_count, 2)

    def test_changed_server_profiles_do_not_share_cached_indexes(self):
        async def build_both():
            version = Version("test:v1", 1, "")
            documents = {"returns.md": "Returns within 30 days."}
            await self.indexes.build(version, documents, plan=self.pipeline.index)
            updated = self.indexes.default_plan(IndexProfile(text_tokens=240))
            await self.indexes.build(version, documents, plan=updated)

        self.client.portal.call(build_both)
        profiles = [profile for _, profile in self.indexes.collections]
        self.assertEqual([profile.text_tokens for profile in profiles], [256, 240])


class ServerConfigurationTests(TestCase):
    @patch.dict(environ, {"ASK_DOCS_EMBEDDING_MODEL": "multi-qa-minilm", "ASK_DOCS_BACKEND": "search"})
    def test_embedding_and_answer_selection_are_server_owned(self):
        pipeline = configured_pipeline(Indexes())
        self.assertEqual(pipeline.index.profile.embedding_model, "multi-qa-minilm")
        self.assertIsNone(pipeline.answer_factory())

    def test_existing_chats_keep_citations_and_drop_legacy_pipeline_metadata(self):
        turn = {"id": "one", "answer": "Answer [1]", "citations": [{"id": "old-passage"}],
                "pipeline": {"answer_model": "previous"}}
        conversation = Conversation.from_row({
            "id": "chat", "title": "Returns", "revision": 1, "state": {"turns": [turn],
                "pending": {"id": "waiting", "question": "Follow-up?", "pipeline": {"chunker": "old"}},
                "last_confirmation": ["previous", {"kind": "answer", "turn": turn}],
            },
        })
        self.assertEqual(conversation.turns[0]["citations"], [{"id": "old-passage"}])
        self.assertNotIn("pipeline", conversation.turns[0])
        self.assertNotIn("pipeline", conversation.last_confirmation[1]["turn"])
        self.assertEqual(conversation.pending.question, "Follow-up?")
