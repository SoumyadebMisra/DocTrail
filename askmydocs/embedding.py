"""Server-approved text embedders, loaded as needed rather than at startup."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

from askmydocs.settings import setting

DEFAULT_EMBEDDING = "minilm"
EMBEDDINGS = {
    DEFAULT_EMBEDDING: ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"),
    "multi-qa-minilm": ("Multi-QA MiniLM", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"),
}


_MODELS = {}
_MODEL_LOCK = Lock()


def _model_source(model_id):
    from huggingface_hub import constants, hf_hub_download

    if constants.HF_HUB_OFFLINE:
        # A cached directory avoids the Hub revision check in SentenceTransformer.
        config = hf_hub_download(model_id, "config.json", local_files_only=True)
        return str(Path(config).parent)
    return model_id


def load_embedding(key):
    backend = setting("ASK_DOCS_EMBEDDING_BACKEND", "torch")
    model_id = EMBEDDINGS[key][1]
    cache_key = (key, backend)
    with _MODEL_LOCK:
        if cache_key not in _MODELS:
            # Free the previous model before loading weights for the next one.
            _MODELS.clear()
            if backend in ("onnx", "onnx-int8"):
                from askmydocs.onnx_embedding import MiniLMOnnx

                _MODELS[cache_key] = MiniLMOnnx(model_id, quantized=backend == "onnx-int8")
            else:
                from sentence_transformers import SentenceTransformer

                _MODELS[cache_key] = SentenceTransformer(_model_source(model_id), device="cpu")
        return _MODELS[cache_key]


def default_model():
    return load_embedding(DEFAULT_EMBEDDING)


@lru_cache(maxsize=1)
def default_tokenizer():
    # Keep text boundaries comparable to the 256/32 MiniLM retrieval experiment.
    model_id = EMBEDDINGS[DEFAULT_EMBEDDING][1]
    if setting("ASK_DOCS_EMBEDDING_BACKEND") in ("onnx", "onnx-int8"):
        from askmydocs.onnx_embedding import chunk_tokenizer

        return chunk_tokenizer(model_id)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(_model_source(model_id), use_fast=True)


if __name__ == "__main__":
    backend = setting("ASK_DOCS_EMBEDDING_BACKEND")
    if backend in ("onnx", "onnx-int8"):
        from askmydocs.onnx_embedding import model_snapshot

        for _, model_id in EMBEDDINGS.values():
            model_snapshot(model_id, quantized=backend == "onnx-int8")
    else:
        for embedding in EMBEDDINGS:
            load_embedding(embedding)
