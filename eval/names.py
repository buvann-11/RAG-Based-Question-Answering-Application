"""Scores factoid and list questions (names) with the official BioASQ measures.

Run: python -m eval.names OUT_FOLDER --cache CACHE --ranked search_results.json --model model.gguf --out results.json
OUT_FOLDER is made by eval.official, search_results.json by eval.search.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .data import load_chunks, load_questions
from .metrics import list_f1, reciprocal_rank
from .model import LocalModel

PASSAGE_LIMIT = 1200
LINE_START = re.compile(r"^\s*(?:[-*•]|\d+[.)](?=\s))?\s*(?:(?:response|answer)s?:)?\s*", re.IGNORECASE)
MAX_TOKENS = {"factoid": 80, "list": 160}
TASKS = {
    "factoid": (
        "Give up to 5 possible answers, the most likely first, one per line. Write only the shortest standard "
        "name, as in a dictionary: no brackets, no extra words, no explanations."
    ),
    "list": (
        "List only the items that directly answer the question, one per line. Write only the shortest standard "
        "name: no brackets, no extra words, no explanations. Do not list anything that is not an answer."
    ),
}


def build_prompt(kind: str, question: str, passages: list[str]) -> str:
    excerpts = "\n\n".join(f"[{i}] {text[:PASSAGE_LIMIT]}" for i, text in enumerate(passages, start=1))
    context = f"Excerpts:\n{excerpts}\n\n" if passages else ""
    return f"{context}Question: {question}\n\n{TASKS[kind]}"


def parse_names(text: str) -> list[str]:
    names: list[str] = []
    for line in text.splitlines():
        name = LINE_START.sub("", line).strip(" .*\"'")
        name = re.sub(r"\s*\[\d+\]$", "", name)
        if name and len(name) <= 100 and name.lower() not in {n.lower() for n in names}:
            names.append(name)
    return names


def load_names(folder: Path, cache: Path, ranked: Path) -> list[dict]:
    """Adds the passages the app's search found to each factoid and list question."""
    questions = json.loads((folder / "names.json").read_text())
    texts = load_chunks(folder, cache)[0].text.tolist()
    found = json.loads(ranked.read_text())["passages"]["both + reranker (the app)"]
    by_id = dict(zip(load_questions(folder, "test").id, found))
    for item in questions:
        item["passages"]["app search"] = [texts[row] for row in by_id[item["id"]]]
    return questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ranked", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    questions = load_names(args.folder, args.cache, args.ranked)
    model = LocalModel(args.model, args.out.with_suffix(".saved.jsonl"))

    results: dict[str, dict] = {}
    for condition in questions[0]["passages"]:
        answers, factoid, lists = {}, [], []
        for item in questions:
            prompt = build_prompt(item["type"], item["question"], item["passages"][condition])
            names = parse_names(model.write(prompt, MAX_TOKENS[item["type"]]))
            answers[item["id"]] = names
            if item["type"] == "factoid":
                synonyms = [name for group in item["answer"] for name in group]
                factoid.append(reciprocal_rank(names, synonyms))
            else:
                lists.append(list_f1(names[:100], item["answer"]))
        results[condition] = {
            "factoid MRR": float(np.mean(factoid)),
            "list F1": float(np.mean(lists)),
            "answers": answers,
        }
        print(condition, {k: round(v, 3) for k, v in results[condition].items() if k != "answers"}, flush=True)
        args.out.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
