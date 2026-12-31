"""Verify a synthetic DocTrail trace by reading it back from LangSmith."""

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langsmith import LangsmithError, NotFoundError, agent_address
from langsmith.utils import LangSmithError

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


async def trace_is_complete(client, trace_id, project_id):
    """Check for a finished root and the probe's direct child across all pages."""
    finished_root = False
    direct_child = False
    async for span in client.traces.list_runs(
        trace_id, project_id=project_id, selects=["ID", "END_TIME", "NAME", "PARENT_RUN_IDS"],
    ):
        if str(span.id) == trace_id:
            finished_root = span.end_time is not None
        elif (
            span.name == "telemetry_smoke_child"
            and span.parent_run_ids
            and str(span.parent_run_ids[-1]) == trace_id
        ):
            direct_child = True
    return finished_root and direct_child


async def verify_probe(parser):
    run = await emit_probe()
    if run is None:
        parser.exit(1, "DocTrail could not start the probe. Check the telemetry warning above.\n")

    client = run.ls_client
    trace_id = str(run.trace_id)
    try:
        await asyncio.to_thread(client.flush, timeout=15)
        destination = agent_address(setting("LANGSMITH_AGENT_ID").strip(),
                                    setting("LANGSMITH_AGENT_ENVIRONMENT").strip())
        project = await client.sessions.resolve(**destination)
        for attempt in range(8):
            try:
                if await trace_is_complete(client, trace_id, project.session_id):
                    print(f"Verified LangSmith trace {trace_id} and its child span.")
                    return
            except NotFoundError:
                # The ingest acknowledgment can precede query visibility.
                pass
            if attempt < 7:
                await asyncio.sleep(2)
    except (LangsmithError, LangSmithError, ValueError, OSError) as error:
        status = getattr(error, "status_code", None)
        detail = f"HTTP {status}" if isinstance(status, int) else type(error).__name__
        parser.exit(1, f"Could not verify trace {trace_id}. LangSmith returned {detail}.\n")
    parser.exit(1, f"Could not read complete trace {trace_id}. Check earlier ingest warnings and workspace access.\n")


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

    asyncio.run(verify_probe(parser))


if __name__ == "__main__":
    main()
