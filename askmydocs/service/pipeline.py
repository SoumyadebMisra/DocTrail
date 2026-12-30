"""Compose the server's retrieval and answer stages for every workspace query."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

from fastapi.concurrency import run_in_threadpool

from askmydocs.answering import build_prompt
from askmydocs.embedding import DEFAULT_EMBEDDING, EMBEDDINGS
from askmydocs.service.comparison import changed_evidence, compare_snapshots, model_diff
from askmydocs.service.intent_router import local_intent_router
from askmydocs.service.rag import GroundedAnswer, IndexPlan, IndexProfile, answer_with_usage, generator
from askmydocs.service.query_router import TABLE_QUERY_HELP, route_query
from askmydocs.service.table_queries import calculate_table_answer
from askmydocs.service.telemetry import trace_stage
from askmydocs.settings import setting
from askmydocs.token_budget import pack_prompt


@dataclass(frozen=True)
class ServerPipeline:
    index: IndexPlan
    answer_factory: Callable
    intent_router: Callable | None = None


def configured_pipeline(indexes, *, generate=None):
    model = setting("ASK_DOCS_EMBEDDING_MODEL").strip() or DEFAULT_EMBEDDING
    if model not in EMBEDDINGS:
        raise ValueError("ASK_DOCS_EMBEDDING_MODEL must be minilm or multi-qa-minilm.")
    plan = indexes.default_plan(IndexProfile(embedding_model=model))
    return ServerPipeline(
        plan, generator if generate is None else generate,
        local_intent_router(setting("ASK_DOCS_ROUTER_MODEL").strip()),
    )


@dataclass(frozen=True)
class PipelineResult:
    evidence: list[dict]
    comparisons: list[dict]
    answer: GroundedAnswer


@dataclass(frozen=True)
class TableEvidence:
    answer: GroundedAnswer | None = None
    rows: list[dict] = field(default_factory=list)
    problem: str | None = None


class RagStages:
    def __init__(self, *, retrieve, context_builder=pack_prompt, prompt_builder=build_prompt,
                 generate_answer=answer_with_usage, compare=compare_snapshots, calculate=calculate_table_answer,
                 router=route_query):
        self.retrieve = retrieve
        self.compare = compare
        self.context_builder = partial(context_builder, render_prompt=prompt_builder)
        self.generate_answer = generate_answer
        self.calculate = calculate
        self.router = router

    async def retrieve_documents(self, pipeline, route, version, documents):
        if route.document_query is None:
            return []
        options = {"documents_only": True} if route.needs_table else {}
        with trace_stage("retrieve_documents"):
            return await self.retrieve(version, documents, route.document_query, plan=pipeline.index, **options)

    async def retrieve_table(self, route, snapshots) -> TableEvidence:
        if route.table_query is None:
            problem = (route.table_problem or TABLE_QUERY_HELP) if route.needs_table_input else None
            return TableEvidence(problem=problem)
        try:
            with trace_stage("calculate_sqlite"):
                answer, rows = await run_in_threadpool(self.calculate, route.table_query, snapshots)
        except ValueError as error:
            if route.document_query is None:
                raise
            return TableEvidence(problem=str(error))
        return TableEvidence(answer, rows)

    async def assemble(self, pipeline, *, route, question, history, compare, snapshots, document_hits, table):
        table_answer, table_rows, table_problem = table.answer, table.rows, table.problem
        if route.document_query is None and table_problem:
            return PipelineResult([], [], GroundedAnswer(table_problem, [], warning="table_clarification"))
        if route.document_query is None and table_answer is not None:
            return PipelineResult(table_rows, [], table_answer)

        comparisons = []
        if compare:
            with trace_stage("compare_versions"):
                comparisons = await run_in_threadpool(self.compare, snapshots, [item["path"] for item in document_hits])
        document_sources = [*changed_evidence(comparisons), *document_hits]
        sources = document_sources
        evidence = document_hits
        if table_answer is not None:
            # Computed results are sources with version, sheet and range, just like retrieved passages.
            computed = [
                {key: value for key, value in source.items() if key != "number"} | {"evidence_kind": "table_result"}
                for source in table_answer.citations
            ]
            documents = [source | {"evidence_kind": "document"}
                         for source in document_sources if "sheet" not in source]
            sources = [*computed, *documents]
            evidence = [*computed, *table_rows, *document_hits]
            if not documents:
                return PipelineResult(evidence, comparisons, GroundedAnswer(
                    f"{table_answer.text}\n\nI couldn't find a document passage for the other part of the question.",
                    table_answer.citations,
                ))

        def answer_question():
            generate = pipeline.answer_factory() if sources else None
            prompt_question = route.document_query if table_problem else question
            return self.generate_answer(prompt_question, sources, history, generate, model_diff(comparisons),
                                        context_builder=self.context_builder)

        with trace_stage("answer"):
            answer = await run_in_threadpool(answer_question)
        if table_answer is not None:
            cited = {source.get("evidence_kind") for source in answer.citations}
            if not {"table_result", "document"} <= cited:
                answer = GroundedAnswer(
                    f"{table_answer.text}\n\nSee the retrieved document passages for the other part of the question.",
                    table_answer.citations, answer.warning, answer.tokens,
                )
        elif table_problem:
            answer = GroundedAnswer(f"{answer.text}\n\nExact table result unavailable. {table_problem}",
                                    answer.citations, answer.warning or "table_clarification", answer.tokens)
        return PipelineResult(evidence, comparisons, answer)
