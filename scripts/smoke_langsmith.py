"""Verify a synthetic DocTrail trace by reading it back from LangSmith."""

import argparse
import asyncio
from pathlib import Path
import re
from time import sleep

from dotenv import load_dotenv
from langsmith.utils import LangSmithNotFoundError

from askmydocs.service.telemetry import _ACTIVE_SPAN, trace_query, trace_stage
from askmydocs.settings import setting


@trace_query("workspace.telemetry_smoke")
async def emit_probe():
    run = _ACTIVE_SPAN.get()
    if run is None:
        return None
    with trace_stage("telemetry_smoke_child"):
        pass
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, help="Optional local dotenv file")
    args = parser.parse_args()
    if args.env_file:
        load_dotenv(args.env_file)
    required = ("LANGSMITH_API_KEY", "LANGSMITH_ENDPOINT", "LANGSMITH_AGENT_ID", "LANGSMITH_AGENT_ENVIRONMENT")
    missing = [name for name in required if not setting(name).strip()]
    if setting("LANGSMITH_TRACING").strip().lower() != "true":
        missing.append("LANGSMITH_TRACING=true")
    if missing:
        parser.exit(2, "Required LangSmith settings: " + ", ".join(missing) + "\n")

    run = asyncio.run(emit_probe())
    if run is None:
        parser.exit(1, "DocTrail could not start the probe. Check the telemetry warning above.\n")

    try:
        run.ls_client.flush(timeout=15)
        for attempt in range(8):
            try:
                saved = run.ls_client.read_run(run.id, load_child_runs=True)
                if (saved.end_time is not None
                        and any(child.name == "telemetry_smoke_child" for child in saved.child_runs or [])):
                    print(f"Verified LangSmith trace {saved.id} and its child span.")
                    return
            except LangSmithNotFoundError:
                # The ingest acknowledgment can precede query visibility.
                pass
            if attempt < 7:
                sleep(2)
    except Exception as error:
        code = re.search(r"\b(401|403|429|500|502|503)\b", str(error))
        detail = f"HTTP {code[0]}" if code else type(error).__name__
        parser.exit(1, f"Could not verify trace {run.id}. LangSmith returned {detail}.\n")
    parser.exit(1, f"Could not read complete trace {run.id}. Check earlier ingest warnings and workspace access.\n")


if __name__ == "__main__":
    main()
