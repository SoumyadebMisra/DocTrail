import argparse
import asyncio
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from langsmith import NotFoundError, PermissionDeniedError

from scripts.smoke_langsmith import trace_is_complete, verify_probe

TRACE_ID = "01a2cb18-cc94-7110-83e1-d64c93de9c9a"
PROJECT_ID = "test-tracing-project"


def span(run_id, *, name="", parents=(), finished=True):
    return SimpleNamespace(id=run_id, name=name, parent_run_ids=list(parents),
                           end_time="completed" if finished else None)


async def spans_across_pages(*pages):
    for page in pages:
        await asyncio.sleep(0)
        for run in page:
            yield run


def api_error(error_type, status):
    return error_type("private error details", response=Mock(status_code=status), body=None)


class LangSmithProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_projected_fields_and_finds_child_after_first_page(self):
        root = span(TRACE_ID)
        child = span("child", name="telemetry_smoke_child", parents=[TRACE_ID])
        client = Mock()
        client.traces.list_runs.return_value = spans_across_pages([root], [child])

        self.assertTrue(await trace_is_complete(client, TRACE_ID, PROJECT_ID))

        client.traces.list_runs.assert_called_once_with(
            TRACE_ID, project_id=PROJECT_ID, selects=["ID", "END_TIME", "NAME", "PARENT_RUN_IDS"],
        )

    async def test_needs_both_finished_root_and_named_direct_child(self):
        root = span(TRACE_ID)
        unfinished = span(TRACE_ID, finished=False)
        child = span("child", name="telemetry_smoke_child", parents=[TRACE_ID])
        grandchild = span("grandchild", name="telemetry_smoke_child", parents=[TRACE_ID, "child"])
        wrong_name = span("different-child", name="other_child", parents=[TRACE_ID])
        for runs in ([unfinished, child], [root, grandchild], [root, wrong_name], [child], [root], []):
            with self.subTest(runs=runs):
                client = Mock()
                client.traces.list_runs.return_value = spans_across_pages(runs)
                self.assertFalse(await trace_is_complete(client, TRACE_ID, PROJECT_ID))

    @patch.dict("os.environ", {"LANGSMITH_AGENT_ID": "doctrail", "LANGSMITH_AGENT_ENVIRONMENT": "local"})
    @patch("scripts.smoke_langsmith.asyncio.sleep", new_callable=AsyncMock)
    @patch("scripts.smoke_langsmith.emit_probe", new_callable=AsyncMock)
    @patch("scripts.smoke_langsmith.trace_is_complete", new_callable=AsyncMock)
    async def test_resolves_destination_once_and_polls_until_both_runs_are_visible(
        self, read_trace, emit, sleep,
    ):
        client = Mock()
        client.sessions.resolve = AsyncMock(return_value=SimpleNamespace(session_id=PROJECT_ID))
        emit.return_value = SimpleNamespace(ls_client=client, trace_id=TRACE_ID)
        read_trace.side_effect = [api_error(NotFoundError, 404), False, True]

        with redirect_stdout(StringIO()) as output:
            await verify_probe(argparse.ArgumentParser())

        emit.assert_awaited_once()
        client.flush.assert_called_once_with(timeout=15)
        client.sessions.resolve.assert_awaited_once_with(kind="AGENT", id="doctrail", environment="LOCAL")
        self.assertEqual(read_trace.await_args_list, [call(client, TRACE_ID, PROJECT_ID)] * 3)
        self.assertEqual(sleep.await_args_list, [call(2), call(2)])
        self.assertIn(f"Verified LangSmith trace {TRACE_ID}", output.getvalue())

    @patch.dict("os.environ", {"LANGSMITH_AGENT_ID": "doctrail", "LANGSMITH_AGENT_ENVIRONMENT": "local"})
    @patch("scripts.smoke_langsmith.emit_probe", new_callable=AsyncMock)
    async def test_reports_workspace_permission_failure_without_api_error_details(self, emit):
        client = Mock()
        client.sessions.resolve = AsyncMock(side_effect=api_error(PermissionDeniedError, 403))
        emit.return_value = SimpleNamespace(ls_client=client, trace_id=TRACE_ID)

        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as result:
            await verify_probe(argparse.ArgumentParser())

        self.assertEqual(result.exception.code, 1)
        self.assertIn("HTTP 403", errors.getvalue())
        self.assertNotIn("private error details", errors.getvalue())
        client.traces.list_runs.assert_not_called()
