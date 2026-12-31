"""Disposable browser-test server. Never use this entry point for a deployment."""

import re
from pathlib import Path
from time import time

from fastapi import Response
from starlette.responses import RedirectResponse
from starlette.staticfiles import StaticFiles

from askmydocs.auth import Actor
from askmydocs.service.api import create_app
from askmydocs.service.identity import Session
from askmydocs.service.rag import Indexes
from askmydocs.service.snapshots import Catalog
from test_versioned_workspace import CopiedStore, FixtureModel, fixture_tokenizer

ORIGIN = "http://127.0.0.1:8060"


def answer(prompt):
    evidence = prompt.split("\n\nRETRIEVED EVIDENCE:\n\n", 1)[1]
    evidence, _ = evidence.rsplit("\n\nUSER QUESTION:\n\n", 1)
    evidence = evidence.split("\n\nEARLIER TURNS:\n\n", 1)[0]
    if "\n\nVERSION DIFFS:\n\n" in evidence:
        return "The deadline changed and the exception was removed. [Source 1] [Source 2]"
    blocks = re.split(r"(?m)^\[Source (\d+)\]\n", evidence)
    for number, passage in zip(blocks[1::2], blocks[2::2], strict=True):
        for days in (30, 45, 60):
            if f"{days} days" in passage:
                return f"International returns are due within {days} days. [Source {number}]"
    return "I couldn't find that in the documents."


app = create_app(
    catalog=Catalog(CopiedStore()), origin=ORIGIN, oidc=False, serve_ui=False,
    indexes=Indexes(model=FixtureModel, tokenizer=fixture_tokenizer), generate=lambda: answer,
)


@app.get("/_fixture/member")
def fixture_member() -> Response:
    sessions = app.state.workspace_sessions
    sessions.items["browser-member"] = Session(
        Actor("owner", True), time() + 600, {"name": "Amelia Chen"},
    )
    response = RedirectResponse("/")
    response.set_cookie(sessions.cookie, "browser-member")
    return response


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "web" / "dist", html=True))
