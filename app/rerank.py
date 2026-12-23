from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from .config import RERANKER_MODEL_NAME

try:
    from sentence_transformers import CrossEncoder
except Exception:  # pragma: no cover
    CrossEncoder = None


class Reranker:
    """Reads the question and a passage together. Slower than the first search
    but more accurate, so it only sees the best few passages."""

    def __init__(self) -> None:
        self._model = None
        if CrossEncoder is not None:
            try:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                self._model = CrossEncoder(RERANKER_MODEL_NAME, max_length=320)
            except Exception:
                self._model = None

    @property
    def available(self) -> bool:
        return self._model is not None

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        return np.asarray(self._model.predict([(query, passage) for passage in passages]), dtype=float)


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
