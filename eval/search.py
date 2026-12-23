"""Scores the app's search on BioASQ. Run: python -m eval.search DATA_FOLDER --split practice"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.config import MAX_CITATIONS, RERANK_CANDIDATES
from app.embeddings import encode_query, get_embedder
from app.rerank import get_reranker
from app.retrieval import ChunkIndex

from .data import load_chunks, load_questions
from .metrics import average_precision, recall

DEPTH = 200


def unique_papers(order: np.ndarray, papers: np.ndarray, depth: int = 10) -> list[int]:
    return list(dict.fromkeys(papers[order].tolist()))[:depth]


def run(folder: Path, split: str, cache: Path) -> tuple[dict[str, list[list[int]]], dict[str, list[list[int]]]]:
    """Returns the ranked papers, and the chunk rows the app would show the language model."""
    questions = load_questions(folder, split)
    chunks, vectors = load_chunks(folder, cache)
    index = ChunkIndex(chunks.text.tolist(), vectors, chunks.paper)
    papers = chunks.paper.to_numpy()
    embedder, reranker = get_embedder(), get_reranker()
    ranked: dict[str, list[list[int]]] = {
        "keyword only": [], "meaning only": [], "both": [], "both + reranker (the app)": []
    }
    passages: dict[str, list[list[int]]] = {name: [] for name in ranked}
    for question in questions.question:
        vector = encode_query(embedder, question)
        orders = {}
        for name, weight in (("keyword only", 0.0), ("meaning only", 1.0), ("both", 0.5)):
            combined, _, _ = index.first_stage(question, vector, semantic_weight=weight)
            orders[name] = np.argsort(-combined, kind="stable")[:DEPTH]
        head, tail = np.split(orders["both"], [RERANK_CANDIDATES])
        orders["both + reranker (the app)"] = np.concatenate([index.rerank(question, head, reranker), tail])
        for name, order in orders.items():
            ranked[name].append(unique_papers(order, papers))
            passages[name].append(order[:MAX_CITATIONS].tolist())
    return ranked, passages


def summarise(ranked: dict[str, list[list[int]]], relevant: list[set]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "MAP@10": float(np.mean([average_precision(r, g) for r, g in zip(lists, relevant)])),
            "recall@10": float(np.mean([recall(r, g) for r, g in zip(lists, relevant)])),
            "first result right": float(np.mean([r[0] in g for r, g in zip(lists, relevant)])),
        }
        for name, lists in ranked.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["practice", "test"], default="practice")
    parser.add_argument("--cache", type=Path, default=Path("data/eval_cache"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ranked, passages = run(args.folder, args.split, args.cache)
    scores = summarise(ranked, load_questions(args.folder, args.split).relevant.tolist())
    print(json.dumps(scores, indent=2))
    if args.out:
        args.out.write_text(json.dumps({"scores": scores, "ranked": ranked, "passages": passages}))


if __name__ == "__main__":
    main()
