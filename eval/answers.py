"""Scores yes/no answers from a small local model, with and without the app's search.

Run: python -m eval.answers DATA_FOLDER --model model.gguf --ranked search_results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.config import MAX_CITATIONS

from .data import load_chunks, load_questions
from .metrics import macro_f1
from .model import LocalModel

PASSAGE_LIMIT = 1200


def build_prompt(question: str, passages: list[str]) -> str:
    if not passages:
        return f"Question: {question}\n\nAnswer the biomedical question with one word, yes or no."
    excerpts = "\n\n".join(f"[{i}] {text[:PASSAGE_LIMIT]}" for i, text in enumerate(passages, start=1))
    return (
        f"Excerpts:\n{excerpts}\n\nQuestion: {question}\n\n"
        "Answer the biomedical question with one word, yes or no."
    )


def summarise(predicted: list[str], actual: list[str]) -> dict[str, float]:
    return {
        "accuracy": float(np.mean([p == a for p, a in zip(predicted, actual)])),
        "macro F1": macro_f1(predicted, actual),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["practice", "test"], default="test")
    parser.add_argument("--cache", type=Path, default=Path("data/eval_cache"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ranked", type=Path, required=True, help="output of eval.search")
    parser.add_argument("--extra", type=Path, help="JSON of {condition: {question id: [passages]}}")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    questions = load_questions(args.folder, args.split)
    texts = load_chunks(args.folder, args.cache)[0].text.tolist()
    found = json.loads(args.ranked.read_text())["passages"]["both + reranker (the app)"]
    extra = json.loads(args.extra.read_text()) if args.extra else {}
    model = LocalModel(args.model, args.out.with_suffix(".saved.jsonl"))

    subset = questions[questions.yes_no.notna()]
    if "type" in subset:
        subset = subset[subset.type == "yesno"]
    actual = subset.yes_no.tolist()
    conditions = {
        "no search": [[] for _ in subset.index],
        "app search, 2 passages": [[texts[i] for i in found[row][:2]] for row in subset.index],
        f"app search, {MAX_CITATIONS} passages": [[texts[i] for i in found[row]] for row in subset.index],
    }
    for name, by_id in extra.items():
        conditions[name] = [by_id[str(question_id)] for question_id in subset.id]

    results = {"always yes": {"predicted": ["yes"] * len(actual), **summarise(["yes"] * len(actual), actual)}}
    for name, passages in conditions.items():
        predicted = [model.yes_or_no(build_prompt(q, p)) for q, p in zip(subset.question, passages)]
        results[name] = {"predicted": predicted}
        results[name].update(summarise(predicted, actual))
        print(name, {key: round(value, 3) for key, value in results[name].items() if key != "predicted"}, flush=True)
        args.out.write_text(json.dumps({"ids": subset.id.astype(str).tolist(), "actual": actual, "results": results}))


if __name__ == "__main__":
    main()
