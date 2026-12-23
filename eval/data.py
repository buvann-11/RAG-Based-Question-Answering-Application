"""Loads the open BioASQ sample (enelpol/rag-mini-bioasq, CC BY 2.5)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.documents import chunk_text
from app.embeddings import get_embedder

PRACTICE_SIZE = 500
SEED = 42


def _questions(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["relevant"] = [{int(n) for n in re.findall(r"\d+", str(ids))} for ids in frame.relevant_passage_ids]
    frame["yes_no"] = frame.answer.str.extract(r"^\s*(yes|no)\b", flags=re.IGNORECASE)[0].str.lower()
    return frame


def load_questions(folder: Path, split: str) -> pd.DataFrame:
    """'practice' is for choosing settings, 'test' only for final numbers."""
    test = _questions(folder / "question-answer-passages/test-00000-of-00001.parquet")
    if split == "test":
        return test
    train = _questions(folder / "question-answer-passages/train-00000-of-00001.parquet")
    passages = pd.read_parquet(folder / "text-corpus/test-00000-of-00001.parquet", columns=["id"])
    known = set(passages.id.astype(int))
    train = train[train.relevant.map(lambda ids: ids <= known)].reset_index(drop=True)
    seen = set(test.question.str.lower().str.strip())
    train = train[~train.question.str.lower().str.strip().isin(seen)]
    return train.sample(PRACTICE_SIZE, random_state=SEED).reset_index(drop=True)


def load_chunks(folder: Path, cache: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Cuts every paper with the app's own chunker and embeds it once."""
    embedder = get_embedder()
    if embedder.uses_fallback:
        raise SystemExit("The embedding model is not downloaded; scores would be meaningless.")
    cache.mkdir(parents=True, exist_ok=True)
    chunk_path, vector_path, info_path = (cache / n for n in ("chunks.parquet", "vectors.npy", "info.json"))
    info = {"model": embedder.model_name}
    if info_path.exists() and json.loads(info_path.read_text()) == info:
        return pd.read_parquet(chunk_path), np.load(vector_path)
    passages = pd.read_parquet(folder / "text-corpus/test-00000-of-00001.parquet")
    rows = [(int(i), chunk) for i, text in zip(passages.id, passages.passage) for chunk in chunk_text(text)]
    chunks = pd.DataFrame(rows, columns=["paper", "text"])
    vectors = embedder.encode(chunks.text).astype("float32")
    chunks.to_parquet(chunk_path)
    np.save(vector_path, vectors)
    info_path.write_text(json.dumps(info))
    return chunks, vectors
