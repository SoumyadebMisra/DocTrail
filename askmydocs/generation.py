"""Server-side answer providers and a cloud smoke test."""

import argparse
from dataclasses import dataclass
from functools import partial
from typing import Callable

from httpx import TransportError
from ollama import Client, ResponseError
from openai import APIConnectionError, APIStatusError, OpenAI
import requests
from askmydocs.settings import setting
from askmydocs.token_budget import MAX_OUTPUT_TOKENS, TokenBudget, token_budget

CLOUD_MODELS = ("glm-5.3-flash", "gpt-oss:20b", "gemma4:31b")
LOCAL_MODELS = ("llama3", "mistral", "gpt-oss:20b", "gpt-oss:120b")
OPENAI_MODELS = ("gpt-6-luna", "gpt-6.2-sol")
GEMINI_MODELS = ("gemini-3.1-flash-lite",)


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class Generation:
    text: str
    usage: TokenUsage
    output_limit_reached: bool = False


@dataclass(frozen=True)
class AnswerModel:
    provider: str
    name: str
    budget: TokenBudget
    request: Callable[[str], str | Generation]

    def __call__(self, prompt: str):
        return self.request(prompt)


def _ollama_usage(input_tokens, output_tokens):
    total = input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None
    return TokenUsage(input_tokens, output_tokens, total)


def _output_limit(requested: int) -> int:
    if requested < 1:
        raise ValueError("The output token budget must be positive.")
    return min(requested, MAX_OUTPUT_TOKENS)


def model_choices(*, provider: str) -> tuple[str, ...]:
    if provider == "gemini":
        return GEMINI_MODELS
    name, defaults = {
        "local": ("OLLAMA_LOCAL_MODELS", LOCAL_MODELS),
        "cloud": ("OLLAMA_CLOUD_MODELS", CLOUD_MODELS),
        "openai": ("OPENAI_MODELS", OPENAI_MODELS),
    }[provider]
    configured = dict.fromkeys(model.strip() for model in setting(name).split(",") if model.strip())
    if configured:
        return tuple(configured)
    if provider == "local" and (default := setting("OLLAMA_MODEL").strip()):
        return tuple(dict.fromkeys((default, *defaults)))
    return defaults


def generate_answer(
    prompt: str, *, model: str, cloud: bool, api_key: str = "",
    max_output_tokens: int = MAX_OUTPUT_TOKENS, context_window: int | None = None, with_usage: bool = False,
) -> str | Generation:
    options = {"temperature": 0, "num_predict": _output_limit(max_output_tokens)}
    if cloud:
        key = api_key.strip()
        if not key:
            raise ValueError("Set OLLAMA_API_KEY before calling Ollama Cloud.")
        client = Client(
            host="https://ollama.com",
            headers={"Authorization": f"Bearer {key}"},
            timeout=120,
        )
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
            options=options,
        )
        text = response.message.content or ""
        if not with_usage:
            return text
        return Generation(text, _ollama_usage(response.prompt_eval_count, response.eval_count),
                          response.done_reason == "length")

    if context_window is not None:
        options["num_ctx"] = context_window
    payload = {"model": model, "prompt": prompt, "stream": False, "options": options}
    if model.partition(":")[0] == "gpt-oss":
        payload["think"] = "low"

    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json=payload,
        timeout=(5, 120),
    )
    response.raise_for_status()
    data = response.json()
    if not with_usage:
        return data["response"]
    return Generation(data["response"], _ollama_usage(data.get("prompt_eval_count"), data.get("eval_count")),
                      data.get("done_reason") == "length")


def generate_openai_answer(
    prompt: str, *, model: str, api_key: str, max_output_tokens: int = MAX_OUTPUT_TOKENS, with_usage: bool = False,
) -> str | Generation:
    key = api_key.strip()
    if not key:
        raise ValueError("Set OPENAI_API_KEY before calling OpenAI.")

    # Leave more of the answer budget for visible text on the built-in models.
    settings = {}
    if model == "gpt-6-luna":
        settings["reasoning"] = {"effort": "none"}
    elif model == "gpt-6.2-sol":
        settings["reasoning"] = {"effort": "low"}
    with OpenAI(api_key=key, base_url="https://api.openai.com/v1", timeout=120) as client:
        response = client.responses.create(
            model=model,
            input=prompt,
            max_output_tokens=_output_limit(max_output_tokens),
            store=False,
            **settings,
        )
    if not with_usage:
        return response.output_text
    usage = response.usage
    tokens = TokenUsage(
        usage.input_tokens, usage.output_tokens, usage.total_tokens,
        getattr(usage.output_tokens_details, "reasoning_tokens", None),
    ) if usage else TokenUsage()
    limit_reached = response.status == "incomplete" and getattr(response.incomplete_details, "reason", None) == "max_output_tokens"
    return Generation(response.output_text, tokens, limit_reached)


def generate_gemini_answer(
    prompt: str, *, model: str, api_key: str, max_output_tokens: int = MAX_OUTPUT_TOKENS, with_usage: bool = False,
) -> str | Generation:
    key = api_key.strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY before calling Gemini.")
    if model not in GEMINI_MODELS:
        raise ValueError("Select a Gemini model configured for this app.")

    config = {"maxOutputTokens": _output_limit(max_output_tokens)}
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key},
        json={
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        },
        timeout=(5, 60),
    )
    response.raise_for_status()
    data = response.json()
    candidates = data.get("candidates") or []
    candidate = candidates[0] if candidates else {}
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    if not with_usage:
        return text
    usage = data.get("usageMetadata") or {}
    input_tokens = usage.get("promptTokenCount")
    total = usage.get("totalTokenCount")
    thinking = usage.get("thoughtsTokenCount")
    visible = usage.get("candidatesTokenCount")
    output = total - input_tokens if total is not None and input_tokens is not None else (
        (visible or 0) + (thinking or 0) if visible is not None or thinking is not None else None
    )
    return Generation(text, TokenUsage(input_tokens, output, total, thinking),
                      candidate.get("finishReason") == "MAX_TOKENS")


ANSWER_PROVIDERS = {
    "local": ("Ollama (local)", generate_answer, None),
    "cloud": ("Ollama Cloud", generate_answer, "OLLAMA_API_KEY"),
    "gemini": ("Gemini", generate_gemini_answer, "GEMINI_API_KEY"),
    "openai": ("OpenAI", generate_openai_answer, "OPENAI_API_KEY"),
}


def make_answer_model(provider, model):
    _, adapter, key_name = ANSWER_PROVIDERS[provider]
    budget = token_budget(provider, model)
    options = {}
    if key_name:
        key = setting(key_name).strip()
        if not key:
            raise ValueError("This answer provider is unavailable. Choose another model.")
        options["api_key"] = key
    if provider in {"local", "cloud"}:
        options["cloud"] = provider == "cloud"
    if provider == "local":
        options["context_window"] = budget.context_window
    return AnswerModel(provider, model, budget, partial(
        adapter, model=model, max_output_tokens=budget.output_budget, with_usage=True, **options,
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one request through an answer provider.")
    parser.add_argument("--provider", choices=("ollama", "openai", "gemini"), default="ollama")
    parser.add_argument("--model", help="Model name for the selected provider")
    args = parser.parse_args()
    provider, label, key_name = {
        "ollama": ("cloud", "Ollama Cloud", "OLLAMA_API_KEY"),
        "openai": ("openai", "OpenAI", "OPENAI_API_KEY"),
        "gemini": ("gemini", "Gemini", "GEMINI_API_KEY"),
    }[args.provider]
    key = setting(key_name).strip()
    if not key:
        raise SystemExit(f"{key_name} is missing from the server environment.")
    models = model_choices(provider=provider)
    model = args.model or models[0]
    if provider == "gemini" and model not in models:
        parser.error("Gemini smoke tests use the configured Gemini model.")

    try:
        prompt = "Say hello in one sentence."
        if provider == "openai":
            reply = generate_openai_answer(prompt, model=model, api_key=key)
        elif provider == "gemini":
            reply = generate_gemini_answer(prompt, model=model, api_key=key)
        else:
            reply = generate_answer(prompt, model=model, cloud=True, api_key=key)
    except (ResponseError, APIStatusError, requests.HTTPError) as error:
        status = error.status_code if isinstance(error, (ResponseError, APIStatusError)) else (
            error.response.status_code if error.response is not None else None
        )
        reasons = {
            401: "Check the API key.",
            402: "Check the account's usage credits.",
            403: "Check project access.",
            404: f"Check availability of {model}.",
            429: "Check the account's quota and rate limits.",
        }
        reason = reasons.get(status, "The provider rejected the request.")
        raise SystemExit(f"{label} returned HTTP {status}. {reason}") from None
    except (APIConnectionError, ConnectionError, TransportError, requests.RequestException):
        raise SystemExit(f"Could not connect to {label}.") from None

    if not reply.strip():
        raise SystemExit("The provider returned no answer text.")
    print(reply)


if __name__ == "__main__":
    main()
