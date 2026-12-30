"""Server-approved text embedders, loaded as needed rather than at startup."""

from functools import lru_cache
from threading import Lock

DEFAULT_EMBEDDING = "minilm"
EMBEDDINGS = {
    DEFAULT_EMBEDDING: ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"),
    "multi-qa-minilm": ("Multi-QA MiniLM", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"),
}


_MODELS = {}
_MODEL_LOCK = Lock()


def _model_source(model_id):
    from huggingface_hub import constants, snapshot_download

    if constants.HF_HUB_OFFLINE:
        # A cached directory avoids the Hub revision check in SentenceTransformer.
        return snapshot_download(model_id, local_files_only=True)
    return model_id


def load_embedding(key):
    from sentence_transformers import SentenceTransformer

    model_id = EMBEDDINGS[key][1]
    with _MODEL_LOCK:
        if key not in _MODELS:
            # Free the previous model before loading weights for the next one.
            _MODELS.clear()
            _MODELS[key] = SentenceTransformer(_model_source(model_id), device="cpu")
        return _MODELS[key]


def default_model():
    return load_embedding(DEFAULT_EMBEDDING)


@lru_cache(maxsize=1)
def default_tokenizer():
    # Keep text boundaries comparable to the 256/32 MiniLM retrieval experiment.
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(_model_source(EMBEDDINGS[DEFAULT_EMBEDDING][1]), use_fast=True)


if __name__ == "__main__":
    for embedding in EMBEDDINGS:
        load_embedding(embedding)
