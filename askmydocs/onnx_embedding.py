"""Serve DocTrail's MiniLM embeddings with ONNX Runtime on the deployment image."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import constants, hf_hub_download, snapshot_download
from tokenizers import Tokenizer


MODEL_FILES = ("onnx/model.onnx", "tokenizer.json", "sentence_bert_config.json")
MAX_BATCH_SIZE = 4


def model_snapshot(model_id):
    return Path(snapshot_download(model_id, allow_patterns=MODEL_FILES, local_files_only=constants.HF_HUB_OFFLINE))


def chunk_tokenizer(model_id):
    path = hf_hub_download(model_id, "tokenizer.json", local_files_only=constants.HF_HUB_OFFLINE)
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def tokenize(text, *, add_special_tokens, **_):
        return {"offset_mapping": tokenizer.encode(text, add_special_tokens=add_special_tokens).offsets}

    return tokenize


class MiniLMOnnx:
    def __init__(self, model_id):
        snapshot = model_snapshot(model_id)
        config = json.loads((snapshot / "sentence_bert_config.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=config["max_seq_length"])
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(snapshot / "onnx/model.onnx"), sess_options=options,
                                           providers=["CPUExecutionProvider"])

    def encode(self, texts):
        embeddings = []
        for start in range(0, len(texts), MAX_BATCH_SIZE):
            batch = self.tokenizer.encode_batch(texts[start:start + MAX_BATCH_SIZE])
            tokens = {
                "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in batch], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids for item in batch], dtype=np.int64),
            }
            hidden, = self.session.run(["last_hidden_state"], tokens)
            # Match the published SentenceTransformer pooling and normalization modules.
            mask = tokens["attention_mask"].astype(np.float32)
            pooled = np.einsum("bsh,bs->bh", hidden, mask) / mask.sum(axis=1, keepdims=True).clip(min=1)
            embeddings.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12))
        return np.concatenate(embeddings) if embeddings else np.empty((0, 384), dtype=np.float32)
