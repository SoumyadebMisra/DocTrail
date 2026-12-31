"""Plan a text-only prompt using the selected generation model's limits."""

from collections import defaultdict
from dataclasses import dataclass
import unicodedata

from askmydocs.answering import build_prompt
from askmydocs.settings import setting

MAX_OUTPUT_TOKENS = 2_000
MAX_PROMPT_TOKENS = 8_192
REQUEST_HEADROOM = 128
DEFAULT_CONTEXT_WINDOW = 4_096


@dataclass(frozen=True)
class ModelLimits:
    context_window: int | None = None
    input_limit: int | None = None
    output_limit: int | None = None


MODEL_LIMITS = {
    ("gemini", "gemini-3.1-flash-lite"): ModelLimits(input_limit=1_048_576, output_limit=65_536),
    ("openai", "gpt-6-luna"): ModelLimits(context_window=1_050_000, output_limit=128_000),
    ("openai", "gpt-6.2-sol"): ModelLimits(context_window=1_050_000, input_limit=922_000, output_limit=128_000),
    ("cloud", "glm-5.3-flash"): ModelLimits(context_window=1_000_000),
    ("cloud", "gpt-oss:20b"): ModelLimits(context_window=131_072),
    ("cloud", "gemma4:31b"): ModelLimits(context_window=262_144),
}


@dataclass(frozen=True)
class TokenBudget:
    limits: ModelLimits
    context_window: int | None
    input_budget: int
    output_budget: int


def token_budget(provider, model):
    listed_model = model.removesuffix(":cloud")
    limits = MODEL_LIMITS.get((provider, listed_model), ModelLimits())
    window = limits.context_window
    if provider == "local" or (window is None and limits.input_limit is None):
        window = DEFAULT_CONTEXT_WINDOW

    configured = setting("ASK_DOCS_CONTEXT_WINDOW").strip()
    if configured:
        try:
            requested = int(configured)
        except ValueError:
            raise ValueError("Set ASK_DOCS_CONTEXT_WINDOW to a whole number of tokens.") from None
        if requested <= MAX_OUTPUT_TOKENS + REQUEST_HEADROOM:
            raise ValueError("ASK_DOCS_CONTEXT_WINDOW must exceed 2,128 tokens.")
        window = min(requested, limits.context_window or requested)

    output_budget = min(MAX_OUTPUT_TOKENS, limits.output_limit or MAX_OUTPUT_TOKENS)
    input_budget = MAX_PROMPT_TOKENS
    if window is not None:
        input_budget = min(input_budget, window - output_budget - REQUEST_HEADROOM)
    if limits.input_limit is not None:
        input_budget = min(input_budget, limits.input_limit - REQUEST_HEADROOM)
    return TokenBudget(limits, window, input_budget, output_budget)


def estimate_tokens(text):
    """A conservative UTF-8 estimate for these text-only requests, before provider framing."""
    return max(len(text.encode("utf-8")), len(unicodedata.normalize("NFKC", text).encode("utf-8")))


def source_context(passages):
    return "\n\n".join(
        f"[Source {number}]\n{item['version_label']} · {item['path']}"
        + (f" · Page {item['page']}" if "page" in item else "")
        + (f" · {item['sheet']}!{item['cell_range']}" if "sheet" in item else "")
        + ("\nComputed table result" if item.get("evidence_kind") == "table_result" else "")
        + f"\n{item['text']}"
        for number, item in enumerate(passages, start=1)
    )


@dataclass(frozen=True)
class PackedPrompt:
    text: str
    labels: dict[int, dict]
    estimated_input: int
    available_passages: int


def pack_prompt(question, evidence, history, comparison, input_budget, *,
                render_prompt=build_prompt, render_sources=source_context, count_tokens=estimate_tokens):
    # Cover each version and, for a mixed question, each available evidence branch.
    candidates = {item["id"]: item for item in evidence}
    by_scope = defaultdict(list)
    for item in candidates.values():
        key = (item.get("version_id") or item["version_label"], item.get("evidence_kind"))
        by_scope[key].append(item)

    chosen = []
    earlier = []
    diffs = []
    comparing = bool(comparison)
    prompt_options = {"comparing": comparing}
    if any(item.get("evidence_kind") == "table_result" for item in candidates.values()):
        prompt_options["combining"] = True
    prompt = render_prompt(question, "", **prompt_options)

    def fit(passages, turns, changes):
        candidate = render_prompt(question, render_sources(passages), history=turns, comparison=changes,
                                  **prompt_options)
        return candidate if count_tokens(candidate) <= input_budget else None

    for hits in by_scope.values():
        for item in hits:
            if candidate := fit([*chosen, item], earlier, diffs):
                chosen.append(item)
                prompt = candidate
                break
        else:
            # Try the smallest complete coverage before giving up on the multi-version answer.
            shortest = [
                min(group, key=lambda item: count_tokens(render_sources([item])))
                for group in by_scope.values()
            ]
            candidate = fit(shortest, earlier, diffs)
            if candidate is None:
                return PackedPrompt(prompt, {}, count_tokens(prompt), len(candidates))
            chosen, prompt = shortest, candidate
            break

    # Each existing diff entry is self-contained. Try its file statuses if excerpts are too large.
    for pair in comparison or ():
        choices = [pair, {**pair, "paths": [
            {"path": file["path"], "kind": file["kind"]} for file in pair["paths"]
        ]}]
        for choice in choices:
            if candidate := fit(chosen, earlier, [*diffs, choice]):
                diffs.append(choice)
                prompt = candidate
                break

    for turn in reversed(history[-2:]):
        item = {"question": turn["question"][:700], "answer": turn["answer"][:700]}
        if candidate := fit(chosen, [item, *earlier], diffs):
            earlier.insert(0, item)
            prompt = candidate
        elif candidate := fit(chosen, [{"question": item["question"]}, *earlier], diffs):
            earlier.insert(0, {"question": item["question"]})
            prompt = candidate

    admitted = {item["id"] for item in chosen}
    for item in candidates.values():
        if item["id"] not in admitted and (candidate := fit([*chosen, item], earlier, diffs)):
            chosen.append(item)
            prompt = candidate

    return PackedPrompt(prompt, dict(enumerate(chosen, start=1)), count_tokens(prompt), len(candidates))
