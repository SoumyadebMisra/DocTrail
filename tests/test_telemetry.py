import os
import unittest
from unittest.mock import patch

from askmydocs.service.telemetry import trace_query, trace_stage


class TelemetryTests(unittest.IsolatedAsyncioTestCase):
    @patch("askmydocs.service.telemetry._client")
    async def test_partial_agent_address_skips_export(self, client):
        @trace_query("test.query")
        async def run():
            return "answer"

        for agent, environment in (("doctrail", ""), ("", "local")):
            with patch.dict(os.environ, {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test-key",
                                         "LANGSMITH_AGENT_ID": agent, "LANGSMITH_AGENT_ENVIRONMENT": environment}):
                with self.assertLogs("askmydocs.service.telemetry", level="WARNING") as logs:
                    self.assertEqual(await run(), "answer")
                self.assertIn("LANGSMITH_AGENT_ENVIRONMENT", logs.output[0])
        client.assert_not_called()

    @patch.dict(os.environ, {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "test-key",
        "LANGSMITH_ENDPOINT": "https://aws.api.smith.langchain.com",
        "LANGSMITH_AGENT_ID": "doctrail",
        "LANGSMITH_AGENT_ENVIRONMENT": "local",
        "LANGSMITH_PROJECT": "old-destination",
        "LANGSMITH_WORKSPACE_ID": "test-workspace",
    })
    @patch("askmydocs.service.telemetry._client")
    async def test_agent_address_routes_the_full_trace(self, client):
        sink = client.return_value

        @trace_query("test.query")
        async def run():
            with trace_stage("example"):
                return "private answer"

        self.assertEqual(await run(), "private answer")
        client.assert_called_once_with("test-key", "https://aws.api.smith.langchain.com", "test-workspace")
        self.assertEqual(sink.create_run.call_count, 2)
        self.assertEqual(sink.update_run.call_count, 2)
        for call in [*sink.create_run.call_args_list, *sink.update_run.call_args_list]:
            self.assertEqual(call.kwargs["address"], {"kind": "AGENT", "id": "doctrail", "environment": "LOCAL"})
            self.assertIsNone(call.kwargs.get("session_name"))
            self.assertFalse(call.kwargs.get("inputs"))
            self.assertFalse(call.kwargs.get("outputs"))

    @patch("askmydocs.service.telemetry._client")
    async def test_tracing_needs_opt_in_and_key(self, client):
        @trace_query("test.query")
        async def run():
            return "answer"

        for enabled, key in (("false", "test-key"), ("true", "")):
            with patch.dict(os.environ, {"LANGSMITH_TRACING": enabled, "LANGSMITH_API_KEY": key}):
                self.assertEqual(await run(), "answer")
        client.assert_not_called()

    @patch.dict(os.environ, {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test-key"})
    @patch("askmydocs.service.telemetry._client")
    async def test_records_error_type_without_message_and_keeps_answer_on_export_failure(self, client):
        sink = client.return_value

        @trace_query("test.query")
        async def run(fail=False):
            with trace_stage("example"):
                if fail:
                    raise ValueError("private error details")
                return "answer"

        with self.assertRaisesRegex(ValueError, "private error details"):
            await run(fail=True)
        self.assertEqual([call.kwargs["error"] for call in sink.update_run.call_args_list],
                         ["ValueError", "ValueError"])
        sink.create_run.side_effect = RuntimeError("export failed")
        with self.assertLogs("askmydocs.service.telemetry", level="WARNING"):
            self.assertEqual(await run(), "answer")
