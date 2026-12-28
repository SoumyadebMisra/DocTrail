# Answer token budgets and usage

The model's **context window** is the room available for input plus generated output when the provider advertises a shared window. A provider can also publish separate input and output limits. MiniLM's embedding limit is independent of answer generation.

| Provider model | Published limits or local allocation |
| --- | --- |
| Gemini 3.1 Flash-Lite | 1,048,576 input and 65,536 output. [Model reference](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite) |
| OpenAI GPT-6 Luna | 1,050,000 shared and 128,000 maximum output. [Model reference](https://developers.openai.com/api/docs/models/gpt-6-luna) |
| OpenAI GPT-6.2 Sol | 1,050,000 shared, 922,000 maximum input, and 128,000 maximum output. [Model reference](https://developers.openai.com/api/docs/models/gpt-6.2-sol) |
| Ollama Cloud GLM-5.3 Flash | 1M shared as advertised. DocTrail uses 1,000,000 for planning. [Model reference](https://ollama.com/library/glm-5.3-flash) |
| Ollama Cloud GPT-OSS 20B | 131,072 shared. [Model reference](https://developers.openai.com/api/docs/models/gpt-oss-20b) |
| Ollama Cloud Gemma 4 31B | 256K shared. [Model reference](https://ollama.com/library/gemma4) |
| Local Ollama | DocTrail requests a 4,096-token allocation by default. Change it with `ASK_DOCS_CONTEXT_WINDOW` if the local model and hardware support a different window. [Runtime reference](https://docs.ollama.com/context-length) |

## How DocTrail packs a request

1. Reserve up to **2,000 output tokens** and leave **128 tokens of headroom** for provider framing. Use at most **8,192 estimated prompt tokens** and apply the model's input and shared limits. For a shared 4,096-token window, this gives the prompt 1,968.
2. Keep the instructions and the full question. Try to fit one complete passage from each version that has retrieved evidence. Then fit version diffs, up to two recent turns, and additional evidence. Large diff excerpts can be replaced with file change labels. Passages are numbered only after deciding which ones fit.
3. Skip generation if the question and evidence cannot fit. The UI can still show the retrieved passages. The data sent to the LLM is held to the prompt budget while the UI can show the full retrieval result.

The planning estimate counts UTF-8 bytes conservatively and is usually much higher than the model's tokenizer count. This keeps the packing pass local and avoids an additional provider request. Read the provider's counts for actual usage. The optional `ASK_DOCS_CONTEXT_WINDOW` sets a shared app cap for hosted models or the allocation for local Ollama. A hosted model absent from the limits table uses a conservative 4,096-token window unless a verified window is configured.

## Checking an answer

Expand **Token usage** under an answer to see the model, input and output counts, total, prompt estimate, and passages sent. Saved chats retain these numbers. Ollama reports input and generated token counts. OpenAI and Gemini report reasoning separately when available, and DocTrail includes it within the displayed output count. Provider responses may omit usage, in which case counts are shown as unreported. [Ollama usage](https://docs.ollama.com/api/usage) · [OpenAI token counts](https://developers.openai.com/api/docs/guides/token-counting) · [Gemini usage metadata](https://aistudio.google.com/api-reference/generate-content)

Run `python -m unittest tests.test_token_budget -v` to check prompt packing, citation integrity, output caps, and provider usage parsing. Search-only turns do not call an LLM and have no token usage entry.
