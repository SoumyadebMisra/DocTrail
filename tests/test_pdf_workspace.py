import asyncio
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from zipfile import ZipFile

import pymupdf
from fastapi.testclient import TestClient

from askmydocs.ingestion import load_chunks
from askmydocs.service.api import create_app
from askmydocs.service.comparison import file_changes
from askmydocs.service.rag import Indexes, index_batches, passages
from askmydocs.service.snapshots import Catalog, Version, archive_documents, read_archive
from tests import test_versioned_workspace as fixtures


def fixture_pdf(policy):
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Parcel delivery manual.")
        page = document.new_page()
        page.insert_text((72, 72), policy)
        for row in range(18):
            page.insert_text((72, 100 + 19 * row), "Warehouse packing inventory and cargo handling requirements.")
        return document.tobytes()


class PdfWorkspaceTests(unittest.TestCase):
    def test_guest_upload_retrieval_and_page_preview(self):
        pdf = fixture_pdf("International refunds require verification code QUASAR-271.")
        app = create_app(catalog=Catalog(), origin=fixtures.ORIGIN, oidc=False, serve_ui=False,
                         indexes=Indexes(model=fixtures.FixtureModel, tokenizer=fixtures.fixture_tokenizer),
                         generate=lambda: lambda _: "The verification code is QUASAR-271. [1]")
        with TestClient(app, headers={"Origin": fixtures.ORIGIN}) as client:
            client.post("/api/session/guest")
            damaged = BytesIO()
            with ZipFile(damaged, "w") as archive:
                archive.writestr("broken.pdf", b"invalid PDF")
            rejected = client.post("/api/projects?name=Broken", content=damaged.getvalue())
            self.assertEqual(rejected.status_code, 400, rejected.text)
            self.assertIn("readable PDF", rejected.json()["detail"])

            data = archive_documents({"manual.PDF": pdf, "shipping.txt": "Shipping takes seven days."})
            self.assertEqual(read_archive(data)["manual.PDF"], pdf)
            imported = client.post("/api/projects?name=Parcel", content=data)
            self.assertEqual(imported.status_code, 201, imported.text)
            path = f"/api/projects/{imported.json()['id']}"
            result = client.post(path + "/conversation/query", json={"question": "@v1 QUASAR-271"})
            self.assertEqual(result.status_code, 200, result.text)
            citation = result.json()["turn"]["citations"][0]
            self.assertEqual((citation["path"], citation["page"], citation["start_line"]), ("manual.PDF", 2, 1))
            self.assertIn("QUASAR-271", citation["text"])
            preview = client.get(f"{path}/versions/{citation['version_id']}/files/{citation['file_id']}")
            self.assertEqual(preview.status_code, 200, preview.text)
            self.assertIn("QUASAR-271", preview.json()["pages"][1])
            self.assertNotIn("QUASAR-271", preview.json()["pages"][0])

    def test_recursive_chunks_and_pdf_diff_keep_page_boundaries(self):
        original = fixture_pdf("International refunds require verification code QUASAR-271.")
        updated = fixture_pdf("International refunds require verification code QUASAR-429.")
        chunks = passages({"manual.pdf": original})
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "manual.pdf").write_bytes(original)
            self.assertEqual(load_chunks(folder, max_words=10, overlap_words=2), chunks)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(0 < len(chunk["text"].split()) <= 100 for chunk in chunks))
        self.assertEqual([chunk["chunk_index"] for chunk in chunks], list(range(len(chunks))))
        self.assertEqual([chunk["page"] for chunk in chunks], [1, *[2] * (len(chunks) - 1)])
        before, after = Version("one:v1", 1, ""), Version("one:v2", 2, "")
        diff = file_changes({"manual.pdf": original}, {"manual.pdf": updated}, before, after)
        hunk = diff[0]["hunks"][0]
        self.assertEqual((hunk["earlier"]["page"], hunk["later"]["page"]), (2, 2))
        self.assertIn("QUASAR-271", hunk["before"])
        self.assertIn("QUASAR-429", hunk["after"])


class AsyncIndexTests(unittest.IsolatedAsyncioTestCase):
    async def test_batched_encoding_leaves_the_event_loop_free(self):
        loop = asyncio.get_running_loop()
        encoding = asyncio.Event()
        resume = Event()
        batches = []
        writes = []

        class Model:
            def encode(self, texts):
                batches.append(texts)
                if len(batches) == 1:
                    loop.call_soon_threadsafe(encoding.set)
                    if not resume.wait(2):
                        raise AssertionError("The event loop should keep running during encoding.")
                return [[float(len(text))] for text in texts]

        class Collection:
            def upsert(self, *, documents, embeddings, **_):
                writes.append(dict(zip(documents, embeddings, strict=True)))

        chunks = [{"text": word, "source": "f.txt", "chunk_index": index}
                  for index, word in enumerate(("first", "second", "third"))]
        task = asyncio.create_task(index_batches(Collection(), Model(), chunks, batch_size=2))
        try:
            await asyncio.wait_for(encoding.wait(), timeout=3)
            self.assertFalse(task.done())
        finally:
            resume.set()
            await task
        self.assertEqual([len(batch) for batch in batches], [2, 1])
        self.assertEqual(writes, [{"first": [5.0], "second": [6.0]}, {"third": [5.0]}])
