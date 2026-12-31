from os import environ
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from askmydocs.generation import (
    AnswerModel, Generation, TokenUsage, generate_answer, generate_gemini_answer, generate_openai_answer,
)
from askmydocs.service.rag import answer_with_usage
from askmydocs.token_budget import estimate_tokens, pack_prompt, token_budget


def passage(number, version, text):
    return {"id": str(number), "version_id": version, "version_label": version,
            "path": "returns.md", "text": text}


class TokenBudgetTests(unittest.TestCase):
    @patch.dict(environ, {"ASK_DOCS_CONTEXT_WINDOW": ""})
    def test_shared_and_separate_limits_allocate_output_first(self):
        self.assertEqual(token_budget("local", "llama3").input_budget, 1_968)
        openai = token_budget("openai", "gpt-6-luna")
        self.assertEqual((openai.context_window, openai.input_budget, openai.output_budget), (1_050_000, 8_192, 2_000))
        gemini = token_budget("gemini", "gemini-3.1-flash-lite")
        self.assertIsNone(gemini.context_window)
        self.assertEqual((gemini.limits.input_limit, gemini.limits.output_limit), (1_048_576, 65_536))
        self.assertEqual((gemini.input_budget, gemini.output_budget), (8_192, 2_000))

    @patch.dict(environ, {"ASK_DOCS_CONTEXT_WINDOW": "4096"})
    def test_pack_preserves_comparison_versions_and_exact_citation_ids(self):
        older = passage(1, "v1", "Returns within 30 days.")
        oversized = passage(2, "v1", "包装 " * 400)
        newer = passage(3, "v2", "Returns within 45 days.")
        question = "How did returns change?"
        diff = [{"before": "v1", "after": "v2", "paths": [
            {"path": "returns.md", "kind": "modified", "changes": [{"before": "old " * 400, "after": "new"}]},
        ]}]
        history = [{"question": "Which deadline?", "answer": "See the returns policy."}]
        generate = Mock(return_value=Generation("Now 45 days. [Source 2]", TokenUsage(310, 28, 338, 10)))
        model = AnswerModel("local", "llama3", token_budget("local", "llama3"), generate)

        answer = answer_with_usage(question, [older, oversized, newer], history, model, diff)

        prompt = generate.call_args.args[0]
        self.assertLessEqual(estimate_tokens(prompt), model.budget.input_budget)
        self.assertIn(question, prompt)
        self.assertIn("Returns within 30 days.", prompt)
        self.assertIn("Returns within 45 days.", prompt)
        self.assertNotIn("包装", prompt)
        self.assertIn('"kind": "modified"', prompt)
        self.assertNotIn("old old old", prompt)
        self.assertEqual([item["id"] for item in answer.citations], ["3"])
        self.assertEqual(answer.tokens["estimated_input"], estimate_tokens(prompt))
        self.assertEqual(answer.tokens["total_tokens"], 338)
        self.assertEqual(answer.tokens["reasoning_tokens"], 10)
        self.assertEqual((answer.tokens["included_passages"], answer.tokens["available_passages"]), (2, 3))

    def test_oversized_question_skips_generation(self):
        generate = Mock()
        result = answer_with_usage("Question " * 2_000, [passage(1, "v1", "Policy")], [], generate)
        self.assertEqual(result.warning, "input_limit")
        self.assertIsNone(result.tokens)
        generate.assert_not_called()

    def test_heavy_input_can_skip_to_a_fitting_passage(self):
        oversized = passage(1, "v1", "😊" * 5_000)
        small = passage(2, "v1", "Returns within 30 days.")
        packed = pack_prompt("What is the deadline?", [oversized, small], [], None, 1_000)
        self.assertEqual(packed.labels, {1: small})
        self.assertLessEqual(packed.estimated_input, 1_000)

    @patch.dict(environ, {"ASK_DOCS_CONTEXT_WINDOW": "4096"})
    def test_output_limit_with_no_visible_answer_still_records_usage(self):
        generate = lambda _: Generation("", TokenUsage(300, 2_000, 2_300), True)
        model = AnswerModel("local", "llama3", token_budget("local", "llama3"), generate)
        answer = answer_with_usage("How long?", [passage(1, "v1", "30 days")], [], model)
        self.assertEqual(answer.warning, "output_limit")
        self.assertEqual(answer.tokens["output_tokens"], 2_000)
        self.assertEqual(answer.citations, [])


class ProviderUsageTests(unittest.TestCase):
    @patch("askmydocs.generation.requests.post")
    def test_ollama_local_applies_allocated_window_and_records_usage(self, post):
        post.return_value.json.return_value = {"response": "Hi", "prompt_eval_count": 50, "eval_count": 12}
        response = generate_answer("hello", model="mistral", cloud=False, context_window=4096, with_usage=True)
        self.assertEqual(post.call_args.kwargs["json"]["options"], {"num_ctx": 4096, "num_predict": 2000, "temperature": 0})
        self.assertEqual(response.usage, TokenUsage(50, 12, 62))

    @patch("askmydocs.generation.Client")
    def test_ollama_cloud_sends_output_limit_and_handles_missing_input_usage(self, client):
        chat = client.return_value.chat
        chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Hi"), prompt_eval_count=None,
                                            eval_count=2000, done_reason="length")
        response = generate_answer("hello", model="glm-5.3-flash", cloud=True, api_key="fixture", with_usage=True)
        self.assertEqual(chat.call_args.kwargs["options"]["num_predict"], 2_000)
        self.assertIsNone(response.usage.total_tokens)
        self.assertTrue(response.output_limit_reached)

    @patch("askmydocs.generation.OpenAI")
    def test_openai_caps_output_and_reports_reasoning(self, client):
        create = client.return_value.__enter__.return_value.responses.create
        create.return_value = SimpleNamespace(
            output_text="Hi", status="complete", usage=SimpleNamespace(input_tokens=20, output_tokens=30,
            total_tokens=50, output_tokens_details=SimpleNamespace(reasoning_tokens=23)),
        )
        result = generate_openai_answer("hello", model="gpt-6-luna", api_key="fixture", max_output_tokens=4000, with_usage=True)
        self.assertEqual(create.call_args.kwargs["max_output_tokens"], 2_000)
        self.assertEqual(result.usage, TokenUsage(20, 30, 50, 23))

    @patch("askmydocs.generation.requests.post")
    def test_gemini_counts_thinking_in_reported_output(self, post):
        post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Thinking", "thought": True}, {"text": "Hi"}]}}],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 15, "thoughtsTokenCount": 8, "totalTokenCount": 43},
        }
        result = generate_gemini_answer("hello", model="gemini-3.1-flash-lite", api_key="fixture", with_usage=True)
        self.assertEqual(post.call_args.kwargs["json"]["generationConfig"]["maxOutputTokens"], 2_000)
        self.assertEqual(result.text, "Hi")
        self.assertEqual(result.usage, TokenUsage(20, 23, 43, 8))
