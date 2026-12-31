"""Publish a single file operation as a new snapshot of the latest version."""

from base64 import b64decode
from binascii import Error as Base64Error
from datetime import datetime, timezone
from typing import Literal

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from askmydocs.auth import require_member
from askmydocs.ingestion import BINARY_EXTENSIONS
from askmydocs.limits import consume
from askmydocs.projects import ProjectConflict
from askmydocs.service.query_api import selected_version
from askmydocs.service.rag import IndexUnavailable
from askmydocs.service.snapshots import Documents, Version, document_bytes, version_id, version_summary
from askmydocs.uploads import MAX_BYTES, MAX_FILES, check_upload_size, document_path


class FileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["add", "replace", "remove"]
    expected_revision: int = Field(ge=1)
    path: str = Field(min_length=1, max_length=1024)
    text: str | None = Field(default=None, max_length=MAX_BYTES)
    file_base64: str | None = Field(default=None, max_length=4 * ((MAX_BYTES + 2) // 3))
    pdf_base64: str | None = Field(default=None, max_length=4 * ((MAX_BYTES + 2) // 3))
    note: str = Field(default="", max_length=240)


def updated_documents(documents: Documents, update: FileUpdate) -> Documents:
    path = update.path
    if "\0" in path:
        raise ValueError("Use a valid file path.")
    relative = document_path(path)
    if relative is None or relative.as_posix() != path:
        raise ValueError("Use a relative path to a Markdown, text, PDF, XLSX, or CSV file.")
    exists = path in documents
    if update.operation == "add":
        if exists:
            raise ValueError("A file already exists at this path. Use Replace file instead.")
        if any(path.startswith(existing + "/") or existing.startswith(path + "/") for existing in documents):
            raise ValueError("A file and a folder cannot share the same path.")
    elif not exists:
        raise ValueError("This file is no longer in the latest version.")

    updated = documents.copy()
    if update.operation == "remove":
        del updated[path]
    else:
        suffix = relative.suffix.lower()
        if suffix in BINARY_EXTENSIONS:
            encoded = update.file_base64
            if update.pdf_base64 is not None:
                if suffix != ".pdf" or encoded is not None:
                    raise ValueError(f"Choose a {suffix} file for this path.")
                encoded = update.pdf_base64
            if encoded is None or update.text is not None:
                raise ValueError(f"Choose a {suffix} file for this path.")
            try:
                text = b64decode(encoded, validate=True)
            except (Base64Error, ValueError) as error:
                raise ValueError("The file upload could not be decoded.") from error
        else:
            if update.text is None or update.pdf_base64 is not None or update.file_base64 is not None:
                raise ValueError("Choose a Markdown or plain-text file for this path.")
            text = update.text.removeprefix("\ufeff")
        if exists and documents[path] == text:
            raise ValueError("This file already has the same contents.")
        updated[path] = text

    if len(updated) > MAX_FILES:
        raise ValueError(f"Keep up to {MAX_FILES} files per project.")
    try:
        total_bytes = sum(len(document_bytes(text)) for text in updated.values())
    except UnicodeEncodeError as error:
        raise ValueError("Save the file as UTF-8 text and try again.") from error
    check_upload_size(total_bytes, MAX_BYTES)
    return updated


def register_file_routes(app, sessions, catalog, indexes, pipeline):
    @app.post("/api/projects/{project_id}/files/update", status_code=201)
    async def update_file(request: Request, project_id: str, update: FileUpdate):
        session = sessions.get(request)
        require_member(session.actor)
        async with session.lock:
            project, versions = await run_in_threadpool(catalog.versions, session.actor, project_id, session.temporary)
            if project.revision != update.expected_revision:
                raise ProjectConflict("A newer version was saved. Open the latest version and try again.")
            base = selected_version(versions, version_id(project.id, project.revision))
            documents = await run_in_threadpool(catalog.load, session.actor, project, base, session.temporary)
            updated = await run_in_threadpool(updated_documents, documents, update)
            # Validate passages before publishing. Index the complete snapshot after saving.
            plan = pipeline.index
            chunks = await run_in_threadpool(plan.load_chunks, updated)
            await run_in_threadpool(consume, session.actor, "index", catalog.store)
            note = update.note.strip() if catalog.version_notes else ""
            saved = await run_in_threadpool(catalog.save, session.actor, project, updated, note)
            version = Version(version_id(project_id, saved.revision), saved.revision,
                              datetime.now(timezone.utc).isoformat(), note or None)
            try:
                await indexes.build(version, updated, plan=plan, chunks=chunks)
                status = "ready"
            except IndexUnavailable:
                status = "failed"
            return {"version": version_summary(version), "base": version_summary(base), "index": status}
