"""Read-only per-version Chroma indexes and grounded answer generation."""

import asyncio
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
import logging
import sqlite3
from tempfile import TemporaryDirectory
from uuid import uuid4

import chromadb
from fastapi.concurrency import run_in_threadpool

from askmydocs.answering import FALLBACK, cited_answer
from askmydocs.generation import (
    AnswerModel, Generation, ANSWER_PROVIDERS, make_answer_model, model_choices,
)
from askmydocs.lexical import build_lexical, lexical_rank, reciprocal_rank_fusion
from askmydocs.embedding import DEFAULT_EMBEDDING, default_model, default_tokenizer, load_embedding
from askmydocs.ingestion import (
    DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS, PassageLimit, page_passages, snapshot_passages, token_passages,
)
from askmydocs.service.snapshots import Documents, Version, file_id
from askmydocs.service.telemetry import trace_stage
from askmydocs.settings import setting
from askmydocs.tables import is_table
from askmydocs.token_budget import MAX_PROMPT_TOKENS, pack_prompt
from askmydocs.vector_store import create_collection, search, upsert_chunks

LOGGER = logging.getLogger(__name__)
HYBRID_CANDIDATES = 30


class IndexUnavailable(Exception):
    def __init__(self, version: Version):
        self.version = version
        super().__init__(f"Search indexing failed for {version.label}. Retry its index and run the question again.")


# The offline evaluation and older callers use the default passage policy.
passages = snapshot_passages


@dataclass(frozen=True)
class IndexProfile:
    text_tokens: int = 256
    text_overlap: int = 32
    pdf_words: int = DEFAULT_MAX_WORDS
    pdf_overlap: int = DEFAULT_OVERLAP_WORDS
    embedding_model: str = DEFAULT_EMBEDDING

    def citation_token(self, chunk_index, page):
        if page is not None:
            if (self.pdf_words, self.pdf_overlap) == (DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS):
                return f"passage-{chunk_index}"
            policy = f"recursive:{self.pdf_words}:{self.pdf_overlap}"
        else:
            policy = f"tokens:{self.text_tokens}:{self.text_overlap}"
        signature = sha256(policy.encode()).hexdigest()[:12]
        return f"passage-{signature}-{chunk_index}"


DEFAULT_INDEX_PROFILE = IndexProfile()


@dataclass(frozen=True)
class IndexPlan:
    profile: IndexProfile
    load_chunks: Callable[[Documents], list[dict]]
    embedder: Callable


async def index_batches(collection, model, chunks, batch_size=32):
    """Encode bounded batches off the event loop, and write each completed batch."""
    if not chunks:
        return
    if len(chunks) > batch_size:
        # Keep similar lengths together across batches to cut padding in MiniLM.
        chunks = sorted(chunks, key=lambda chunk: len(chunk["text"]), reverse=True)
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors = await asyncio.to_thread(model.encode, [chunk["text"] for chunk in batch])
        await run_in_threadpool(upsert_chunks, collection, batch, vectors)


@dataclass
class SnapshotIndex:
    collection: chromadb.Collection
    lexical: sqlite3.Connection | None


def hybrid_search(question, index, model, *, sources=None):
    # Rank the same stored passages in both channels. Fusion uses ranks on one common scale.
    with trace_stage("minilm_and_chroma"):
        dense = search(question, index.collection, model, k=HYBRID_CANDIDATES, sources=sources)
    by_id = {hit["id"]: hit for hit in dense}
    with trace_stage("bm25_search"):
        lexical = lexical_rank(index.lexical, question, limit=HYBRID_CANDIDATES, sources=sources)
    ranked = reciprocal_rank_fusion(by_id, lexical)[:3]
    missing = [identifier for identifier in ranked if identifier not in by_id]
    if missing:
        records = index.collection.get(ids=missing, include=["documents", "metadatas"])
        for identifier, text, metadata in zip(records["ids"], records["documents"], records["metadatas"], strict=True):
            by_id[identifier] = {"text": text, **metadata}
    return [by_id[identifier] for identifier in ranked]


class Indexes:
    def __init__(self, model=default_model, capacity=4, *, tokenizer=default_tokenizer,
                 load_passages=snapshot_passages, write_embeddings=index_batches, fused_search=hybrid_search):
        self.model = model
        self.capacity = capacity
        self.write_embeddings = write_embeddings
        self.tokenizer = tokenizer
        self.load_passages = load_passages
        self.fused_search = fused_search
        self.collections = OrderedDict()
        self.failures = OrderedDict()
        self.lock = asyncio.Lock()
        self.building = set()
        self.client = None
        self.index_directory = None

    def default_plan(self, profile=DEFAULT_INDEX_PROFILE):
        def text_chunks(text):
            return token_passages(text, tokenizer=self.tokenizer(), max_tokens=profile.text_tokens,
                                  overlap_tokens=profile.text_overlap)

        pdf_chunks = partial(page_passages, recursive=True, max_words=profile.pdf_words,
                             overlap_words=profile.pdf_overlap)
        load_chunks = partial(self.load_passages, text_chunks=text_chunks, pdf_chunks=pdf_chunks)
        embedder = (lambda: self.model()) if profile.embedding_model == DEFAULT_EMBEDDING else partial(
            load_embedding, profile.embedding_model,
        )
        return IndexPlan(profile, load_chunks, embedder)

    async def _index(self, key, documents, chunks, plan):
        if chunks is None:
            with trace_stage("parse_and_chunk"):
                chunks = await run_in_threadpool(plan.load_chunks, documents)
        if self.client is None:
            if setting("ASK_DOCS_TEMP_DISK_INDEX") == "1":
                # Keep SQLite's write log and index data off the Python heap on small hosts.
                self.index_directory = TemporaryDirectory(prefix="doctrail-index-")
                self.client = await run_in_threadpool(chromadb.PersistentClient, path=self.index_directory.name)
            else:
                self.client = await run_in_threadpool(chromadb.EphemeralClient)
        if len(self.collections) >= self.capacity:
            _, oldest = self.collections.popitem(last=False)
            await self._discard(oldest)
        name = f"version-{uuid4().hex}"
        collection = await run_in_threadpool(create_collection, self.client, name)
        lexical = None
        try:
            if chunks:
                with trace_stage("load_embedding_model"):
                    model = await run_in_threadpool(plan.embedder)
                with trace_stage("embed_and_store_vectors"):
                    await self.write_embeddings(collection, model, chunks)
            if chunks:
                rows = [(f"{c['source']}#{c['chunk_index']}", c["text"]) for c in chunks]
                with trace_stage("build_bm25_index"):
                    lexical = await run_in_threadpool(build_lexical, rows)
        except BaseException:
            await run_in_threadpool(self.client.delete_collection, name)
            raise
        index = SnapshotIndex(collection, lexical)
        self.collections[key] = index
        self.failures.pop(key, None)
        return index

    async def _discard(self, index):
        if index.lexical is not None:
            index.lexical.close()
        await run_in_threadpool(self.client.delete_collection, index.collection.name)

    def status(self, snapshot_id, profile=DEFAULT_INDEX_PROFILE):
        key = (snapshot_id, profile)
        if key in self.collections:
            return "ready"
        if key in self.building:
            return "indexing"
        return "failed" if key in self.failures else "not indexed"

    def _failed(self, key, version, error):
        LOGGER.exception("Index operation failed for snapshot %s with %s", version.id, key[1])
        self.failures[key] = True
        self.failures.move_to_end(key)
        while len(self.failures) > self.capacity:
            self.failures.popitem(last=False)
        raise IndexUnavailable(version) from error

    async def _build(self, key, version, documents, plan, chunks=None):
        # Callers hold the index lock. A ready index needs no background build task.
        if key in self.collections:
            self.collections.move_to_end(key)
            return self.collections[key]
        self.building.add(key)
        # A disconnected client can stop waiting while the snapshot build finishes safely.
        try:
            with trace_stage("build_snapshot_index"):
                build = asyncio.create_task(self._index(key, documents, chunks, plan))
                return await asyncio.shield(build)
        except asyncio.CancelledError:
            await asyncio.gather(build, return_exceptions=True)
            raise
        except PassageLimit:
            raise
        except Exception as error:
            self._failed(key, version, error)
        finally:
            self.building.discard(key)

    async def build(self, version, documents, *, plan=None, chunks=None):
        plan = plan or self.default_plan()
        key = (version.id, plan.profile)
        async with self.lock:
            await self._build(key, version, documents, plan, chunks)

    async def retrieve(self, version, documents, question, *, plan=None, documents_only=False):
        sources = tuple(path for path in documents if not is_table(path)) if documents_only else None
        if sources == ():
            return []
        plan = plan or self.default_plan()
        key = (version.id, plan.profile)
        async with self.lock:
            index = await self._build(key, version, documents, plan)
            try:
                hits = []
                if index.lexical is not None:
                    def search_ready_index():
                        options = {"sources": sources} if sources is not None else {}
                        return self.fused_search(question, index, plan.embedder(), **options)

                    with trace_stage("hybrid_search"):
                        hits = await run_in_threadpool(search_ready_index)
            except Exception as error:
                self.collections.pop(key, None)
                await self._discard(index)
                self._failed(key, version, error)
        return [citation(version, hit["source"], hit["text"], hit["start_line"], hit["end_line"],
                         token=(f'table-{hit["chunk_index"]}' if "sheet" in hit else
                                plan.profile.citation_token(hit["chunk_index"], hit.get("page"))),
                         page=hit.get("page"), sheet=hit.get("sheet"), cell_range=hit.get("cell_range")) for hit in hits]


def citation(version: Version, path: str, text: str, start: int, end: int, *, token: str, page: int | None = None,
             sheet: str | None = None, cell_range: str | None = None) -> dict:
    source = file_id(path)
    return {"id": f"{version.id}:{source}:{token}", "version_id": version.id,
            "version_label": version.label, "file_id": source, "path": path,
            "text": text, "start_line": start, "end_line": end,
            **({"page": page} if page is not None else {}),
            **({"sheet": sheet, "cell_range": cell_range} if sheet is not None else {})}


def generator():
    """Resolve the server-configured provider and answer model."""
    provider = setting("ASK_DOCS_BACKEND", "search")
    if provider not in ANSWER_PROVIDERS:
        return None
    _, _, key_name = ANSWER_PROVIDERS[provider]
    if key_name and not setting(key_name).strip():
        return None
    choices = model_choices(provider=provider)
    model = setting("ASK_DOCS_ANSWER_MODEL").strip() or choices[0]
    if model not in choices:
        raise ValueError("ASK_DOCS_ANSWER_MODEL must be included in the configured provider's model list.")
    return make_answer_model(provider, model)


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    citations: list[dict]
    warning: str | None = None
    tokens: dict | None = None


def answer_with_usage(question, evidence, history, generate, comparison=None, *,
                      context_builder=pack_prompt, citation_checker=cited_answer):
    if not evidence:
        return GroundedAnswer(FALLBACK, [])
    if generate is None:
        return GroundedAnswer("Answer generation is disabled. Review the retrieved passages below.", [])

    budget = generate.budget if isinstance(generate, AnswerModel) else None
    with trace_stage("pack_prompt"):
        packed = context_builder(
            question, evidence, history, comparison, budget.input_budget if budget else MAX_PROMPT_TOKENS,
        )
    if not packed.labels:
        message = "The question and evidence exceed this model's input budget. Try a shorter question or fewer versions."
        return GroundedAnswer(message, [], "input_limit")

    try:
        with trace_stage("generate_answer"):
            response = generate(packed.text)
        text = response.text if isinstance(response, Generation) else response
        answer, used = citation_checker(text, packed.labels)
    except Exception:
        LOGGER.warning("Answer provider unavailable")
        return GroundedAnswer("An answer could not be generated. Review the retrieved passages below.",
                              [], "provider_unavailable")

    tokens = None
    warning = None
    if isinstance(response, Generation):
        if response.output_limit_reached:
            warning = "output_limit"
            if not used:
                answer = "The model reached its output limit before producing a citable answer. Try a narrower question."
        if budget:
            tokens = {
                "provider": generate.provider, "model": generate.name,
                "context_window": budget.context_window,
                "model_input_limit": budget.limits.input_limit,
                "model_output_limit": budget.limits.output_limit,
                "input_budget": budget.input_budget, "output_budget": budget.output_budget,
                "estimated_input": packed.estimated_input,
                "included_passages": len(packed.labels), "available_passages": packed.available_passages,
                **asdict(response.usage),
            }
    return GroundedAnswer(answer, [{"number": number, **item} for number, item in used.items()], warning, tokens)


def answer_question(question, evidence, history, generate, comparison=None):
    """Keep the text, citations, and warning API used by the offline experiments."""
    result = answer_with_usage(question, evidence, history, generate, comparison)
    return result.text, result.citations, result.warning
