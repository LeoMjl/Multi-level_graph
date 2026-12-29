"""Local dense retrieval for the global dependency channel."""
from __future__ import annotations

import os
from functools import lru_cache
from threading import Lock

import numpy as np


_load_lock = Lock()


@lru_cache(maxsize=1)
def _load_encoder(source: str):
    from transformers import AutoModel, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = AutoModel.from_pretrained(source, local_files_only=True, use_safetensors=True)
    except OSError as exc:
        raise RuntimeError(
            "Set M3_DENSE_ENCODER to a local BGE English model directory "
            "with tokenizer files and model.safetensors."
        ) from exc
    return tokenizer, model.eval()


class DenseIndex:
    """Share model weights across tasks but cache embeddings only within one task."""

    def __init__(self, source: str | None = None):
        self.source = (source or os.getenv("M3_DENSE_ENCODER") or
                       os.getenv("WORKFLOW_ENCODER") or "BAAI/bge-small-en-v1.5")
        self._vectors: dict[str, np.ndarray] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        import torch

        with _load_lock:
            tokenizer, model = _load_encoder(self.source)
        with torch.inference_mode():
            batch = tokenizer(texts, truncation=True, max_length=512,
                              padding=True, return_tensors="pt")
            vectors = model(**batch).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(vectors.float()).cpu().numpy()

    def scores(self, query: str, documents: dict[str, str]) -> dict[str, float]:
        if not documents:
            return {}
        # Key by content so state rewrites never reuse stale embeddings.
        missing = [t for t in dict.fromkeys([query, *documents.values()])
                   if t not in self._vectors]
        for start in range(0, len(missing), 16):
            texts = missing[start:start + 16]
            self._vectors.update(zip(texts, self._encode(texts)))
        matrix = np.stack([self._vectors[t] for t in documents.values()])
        return dict(zip(documents, (matrix @ self._vectors[query]).tolist()))
