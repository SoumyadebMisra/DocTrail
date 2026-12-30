"""Conversation routes. One project owns each conversation and pending question."""

from uuid import UUID, uuid4

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from askmydocs.limits import consume
from askmydocs.service.chat_history import create_chat, delete_chat, list_chats, open_chat, save_chat
from askmydocs.service.conversations import Pending, Scope, confirm, resolve, strip_version_tags
from askmydocs.service.snapshots import Unavailable, version_summary
from askmydocs.service.telemetry import trace_query, trace_stage


def selected_version(versions, snapshot_id: str):
    version = next((item for item in versions if item.id == snapshot_id), None)
    if version is None:
        raise Unavailable("This saved version is unavailable or has expired.")
    return version


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4_000)


class Selection(BaseModel):
    version_ids: list[str] = Field(min_length=1, max_length=10)


class ChatCreation(BaseModel):
    initial: bool = False


class ChatRename(BaseModel):
    title: str = Field(max_length=80)


def picker(conversation, versions, scope, *, message=None):
    suggested = scope.ids or tuple(v.id for v in versions[:1])
    return {
        "kind": "selection", "pending_id": conversation.pending.id, "chat_title": conversation.title,
        "question": conversation.pending.question, "minimum": scope.minimum,
        "selected": suggested, "reason": message or scope.reason,
        "versions": [version_summary(version) for version in versions],
    }


def register_query_routes(app, sessions, catalog, *, indexes, pipeline, orchestrator):
    async def current(session, project_id, chat_id):
        with trace_stage("load_project_and_chat"):
            project, versions = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
            conversation = await run_in_threadpool(
                open_chat, session, project, catalog.store, str(chat_id) if chat_id else None,
            )
        return project, versions, conversation

    async def run_query(session, project, versions, conversation, question, scope):
        with trace_stage("check_query_budget"):
            await run_in_threadpool(consume, session.actor, "ask", catalog.store)
        selected = [selected_version(versions, identifier) for identifier in scope.ids]
        # Keep prior text as conversational context; always retrieve against this message's selection.
        clean = strip_version_tags(question).strip() or question
        search_text = clean
        if len(clean.split()) < 12 and conversation.turns:
            search_text += "\nEarlier topics: " + " ".join(turn["question"][:250] for turn in conversation.turns[-3:])
        def load_snapshot(version):
            return catalog.load(session.actor, project, version, session.temporary)

        result = await orchestrator.run(
            pipeline, versions=selected, load_snapshot=load_snapshot, question=question,
            search_text=search_text, history=conversation.turns, compare=scope.comparison,
        )
        answer = result.answer
        turn = {"id": uuid4().hex, "question": question, "answer": answer.text, "evidence": result.evidence,
                "citations": answer.citations, "versions": [version_summary(version) for version in selected],
                "warning": answer.warning, "comparison": result.comparisons,
                **({"tokens": answer.tokens} if answer.tokens is not None else {})}
        conversation.record(turn, scope.ids)
        return {"kind": "answer", "turn": turn, "default": conversation.default}

    async def attempt(session, project, versions, conversation, question, scope):
        try:
            return await run_query(session, project, versions, conversation, question, scope)
        except Unavailable as error:
            _, refreshed = await run_in_threadpool(catalog.versions, session.actor, project.id, session.temporary)
            refreshed = [version for version in refreshed if version.id != error.snapshot_id]
            available = {version.id for version in refreshed}
            preserved = tuple(item for item in scope.ids if item in available)
            conversation.pending = conversation.pending or Pending(question)
            return picker(conversation, refreshed, Scope(preserved, scope.comparison),
                          message="A selected snapshot became unavailable. Choose the versions to use.")

    @app.get("/api/projects/{project_id}/chats")
    async def chats(request: Request, project_id: str):
        session = sessions.get(request)
        async with session.lock:
            project, _ = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
            return await run_in_threadpool(list_chats, session, project, catalog.store)

    @app.post("/api/projects/{project_id}/chats", status_code=201)
    async def new_chat(request: Request, project_id: str, payload: ChatCreation):
        session = sessions.get(request)
        async with session.lock:
            project, _ = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
            return await run_in_threadpool(create_chat, session, project, catalog.store, initial=payload.initial)

    @app.patch("/api/projects/{project_id}/chats/{chat_id}")
    async def rename(request: Request, project_id: str, chat_id: UUID, payload: ChatRename):
        title = payload.title.strip()
        if not title or "\0" in title:
            raise ValueError("Enter a valid chat name.")
        session = sessions.get(request)
        async with session.lock:
            project, _, conversation = await current(session, project_id, chat_id)
            conversation.title = title
            conversation.named = True
            await run_in_threadpool(save_chat, session, project, catalog.store, conversation)
            return conversation.label()

    @app.delete("/api/projects/{project_id}/chats/{chat_id}")
    async def delete(request: Request, project_id: str, chat_id: UUID):
        session = sessions.get(request)
        async with session.lock:
            project, _ = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
            await run_in_threadpool(delete_chat, session, project, catalog.store, str(chat_id))
            return {"deleted": True}

    @app.get("/api/projects/{project_id}/conversation")
    async def get_conversation(request: Request, project_id: str, chat_id: UUID | None = None):
        session = sessions.get(request)
        async with session.lock:
            _, versions, conversation = await current(session, project_id, chat_id)
            pending = conversation.pending
            return {**conversation.summary(), "pending": (
                picker(conversation, versions, resolve(pending.question, versions, conversation.default))
                if pending else None
            )}

    @app.post("/api/projects/{project_id}/conversation/reset")
    async def reset_conversation(request: Request, project_id: str):
        session = sessions.get(request)
        async with session.lock:
            project, _ = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
            chat = await run_in_threadpool(create_chat, session, project, catalog.store)
            session.legacy_chat_ids[project_id] = chat["id"]
            return {**chat, "default": [], "turns": []}

    @app.post("/api/projects/{project_id}/conversation/scope")
    async def set_scope(request: Request, project_id: str, selection: Selection, chat_id: UUID | None = None):
        session = sessions.get(request)
        async with session.lock:
            project, versions, conversation = await current(session, project_id, chat_id)
            conversation.default = confirm(selection.version_ids, versions)
            await run_in_threadpool(save_chat, session, project, catalog.store, conversation)
            return {"default": conversation.default}

    @app.post("/api/projects/{project_id}/conversation/query")
    @trace_query("workspace.query")
    async def query(request: Request, project_id: str, payload: Question, chat_id: UUID | None = None):
        question = payload.question.strip()
        if not question:
            raise ValueError("Enter a question first.")
        session = sessions.get(request)
        async with session.lock:
            project, versions, conversation = await current(session, project_id, chat_id)
            conversation.pending = None
            conversation.name_from(question)
            scope = resolve(question, versions, conversation.default)
            if scope.reason:
                conversation.pending = Pending(question)
                result = picker(conversation, versions, scope)
            else:
                result = await attempt(session, project, versions, conversation, question, scope)
            with trace_stage("save_chat"):
                await run_in_threadpool(save_chat, session, project, catalog.store, conversation)
            return {**result, "chat_title": conversation.title}

    @app.post("/api/projects/{project_id}/conversation/pending/{pending_id}")
    @trace_query("workspace.confirm_query")
    async def confirm_query(request: Request, project_id: str, pending_id: str, selection: Selection, chat_id: UUID | None = None):
        session = sessions.get(request)
        async with session.lock:
            project, versions, conversation = await current(session, project_id, chat_id)
            if conversation.last_confirmation and conversation.last_confirmation[0] == pending_id:
                previous = conversation.last_confirmation[1]
                if {v["id"] for v in previous["turn"]["versions"]} <= {v.id for v in versions}:
                    return {**previous, "chat_title": conversation.title}
                conversation.pending = Pending(previous["turn"]["question"])
                scope = resolve(conversation.pending.question, versions, conversation.default)
                await run_in_threadpool(save_chat, session, project, catalog.store, conversation)
                return picker(conversation, versions, scope, message="A previously selected snapshot is unavailable.")
            pending = conversation.pending
            if pending is None or pending.id != pending_id:
                raise HTTPException(409, "That pending question was replaced. Send the question again.")
            scope = resolve(pending.question, versions, conversation.default)
            try:
                ids = confirm(selection.version_ids, versions, minimum=scope.minimum)
            except ValueError as error:
                allowed = {v.id for v in versions}
                valid = tuple(i for i in selection.version_ids if i in allowed)
                return picker(conversation, versions, Scope(valid, scope.comparison), message=str(error))
            result = await attempt(session, project, versions, conversation, pending.question,
                                   Scope(ids, scope.comparison))
            if result["kind"] == "answer":
                conversation.last_confirmation = (pending_id, result)
            with trace_stage("save_chat"):
                await run_in_threadpool(save_chat, session, project, catalog.store, conversation)
            return {**result, "chat_title": conversation.title}

    @app.get("/api/projects/{project_id}/versions/{snapshot_id}/index")
    async def index_status(request: Request, project_id: str, snapshot_id: str):
        session = sessions.get(request)
        _, versions = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
        version = selected_version(versions, snapshot_id)
        return {"status": indexes.status(version.id, pipeline.index.profile)}

    @app.post("/api/projects/{project_id}/versions/{snapshot_id}/index")
    async def retry_index(request: Request, project_id: str, snapshot_id: str):
        session = sessions.get(request)
        project, versions = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
        version = selected_version(versions, snapshot_id)
        await run_in_threadpool(consume, session.actor, "index", catalog.store)
        documents = await run_in_threadpool(catalog.load, session.actor, project, version, session.temporary)
        await indexes.build(version, documents, plan=pipeline.index)
        return {"status": "ready"}
