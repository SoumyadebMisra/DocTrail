"""Orchestrate DocTrail's authorized query stages with LangGraph."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

from fastapi.concurrency import run_in_threadpool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from askmydocs.service.natural_table import route_natural_table
from askmydocs.service.pipeline import PipelineResult, RagStages, ServerPipeline, TableEvidence
from askmydocs.service.query_router import QueryRoute, has_table_command
from askmydocs.service.snapshots import Documents, Version
from askmydocs.service.telemetry import trace_stage


@dataclass(frozen=True)
class QueryDependencies:
    pipeline: ServerPipeline
    load_snapshot: Callable[[Version], Documents]


class QueryRequest(TypedDict):
    versions: list[Version]
    question: str
    search_text: str
    history: list[dict]
    compare: bool


class QueryResult(TypedDict):
    result: PipelineResult


class QueryState(QueryRequest, total=False):
    route: QueryRoute
    snapshots: list[tuple[Version, Documents]]
    document_hits: list[dict]
    table: TableEvidence
    result: PipelineResult


async def retrieval_branches(state: QueryState):
    route = state["route"]
    if route.document_query is None:
        return "answer_table"
    if route.table_query is None:
        return "answer_documents"
    return ["retrieve_documents", "retrieve_table"]


class LangGraphOrchestrator(RagStages):
    def __init__(self, **dependencies):
        super().__init__(**dependencies)
        workflow = StateGraph(
            QueryState, input_schema=QueryRequest, output_schema=QueryResult, context_schema=QueryDependencies,
        )
        workflow.add_node("prepare", self._prepare)
        workflow.add_node("answer_documents", self._answer_documents)
        workflow.add_node("answer_table", self._answer_table)
        workflow.add_node("retrieve_documents", self._retrieve_documents)
        workflow.add_node("retrieve_table", self._retrieve_table)
        workflow.add_node("assemble_answer", self._assemble_answer)
        workflow.add_edge(START, "prepare")
        workflow.add_conditional_edges(
            "prepare", retrieval_branches,
            ["answer_documents", "answer_table", "retrieve_documents", "retrieve_table"],
        )
        workflow.add_edge("answer_documents", END)
        workflow.add_edge("answer_table", END)
        workflow.add_edge(["retrieve_documents", "retrieve_table"], "assemble_answer")
        workflow.add_edge("assemble_answer", END)
        self.graph = workflow.compile()

    async def _prepare(self, state: QueryState, runtime: Runtime[QueryDependencies]):
        question, search_text = state["question"], state["search_text"]
        with trace_stage("route_rules"):
            route = self.router(question, search_text)
        load = runtime.context.load_snapshot
        with trace_stage("load_snapshots"):
            snapshots = [(version, await run_in_threadpool(load, version)) for version in state["versions"]]
        if not has_table_command(question):
            with trace_stage("route_natural_table"):
                route = await run_in_threadpool(route_natural_table, question, route, snapshots)
            planner = runtime.context.pipeline.intent_router
            if planner is not None and not route.needs_table:
                with trace_stage("route_model"):
                    route = await run_in_threadpool(planner, question, search_text, route, snapshots)
        return {"route": route, "snapshots": snapshots}

    async def _document_hits(self, state: QueryState, pipeline: ServerPipeline):
        hits = []
        for version, documents in state["snapshots"]:
            hits.extend(await self.retrieve_documents(pipeline, state["route"], version, documents))
        return hits

    async def _retrieve_documents(self, state: QueryState, runtime: Runtime[QueryDependencies]):
        return {"document_hits": await self._document_hits(state, runtime.context.pipeline)}

    async def _retrieve_table(self, state: QueryState):
        return {"table": await self.retrieve_table(state["route"], state["snapshots"])}

    async def _answer_documents(self, state: QueryState, runtime: Runtime[QueryDependencies]):
        pipeline = runtime.context.pipeline
        hits = await self._document_hits(state, pipeline)
        table = await self.retrieve_table(state["route"], state["snapshots"])
        return await self._finish(state, pipeline, hits, table)

    async def _answer_table(self, state: QueryState, runtime: Runtime[QueryDependencies]):
        table = await self.retrieve_table(state["route"], state["snapshots"])
        return await self._finish(state, runtime.context.pipeline, [], table)

    async def _assemble_answer(self, state: QueryState, runtime: Runtime[QueryDependencies]):
        return await self._finish(state, runtime.context.pipeline, state["document_hits"], state["table"])

    async def _finish(self, state: QueryState, pipeline: ServerPipeline, hits: list[dict], table: TableEvidence):
        result = await self.assemble(
            pipeline, route=state["route"], question=state["question"], history=state["history"],
            compare=state["compare"], snapshots=state["snapshots"], document_hits=hits, table=table,
        )
        return {"result": result}

    async def run(self, pipeline, *, versions, load_snapshot, question, search_text, history, compare):
        # Explicit timing spans never serialize the raw LangGraph state.
        with tracing_context(enabled=False), trace_stage("langgraph"):
            state = await self.graph.ainvoke(
                {"versions": list(versions), "question": question, "search_text": search_text,
                 "history": history, "compare": compare},
                context=QueryDependencies(pipeline, load_snapshot),
            )
        return state["result"]
