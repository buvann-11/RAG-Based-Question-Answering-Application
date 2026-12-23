"""Scores factoid and list questions (names) with the official BioASQ measures.

Run: python -m eval.names OUT_FOLDER --cache CACHE --ranked search_results.json --model model.gguf --out results.json
OUT_FOLDER is made by eval.official, search_results.json by eval.search.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from llama_cpp import Llama

from .data import load_chunks, load_questions
from .metrics import list_f1, reciprocal_rank

CONTEXT_SIZE = 4096
PASSAGE_LIMIT = 1200
LINE_START = re.compile(r"^\s*(?:[-*•]|\d+[.)])?\s*(?:(?:response|answer)s?:)?\s*", re.IGNORECASE)
MAX_TOKENS = {"factoid": 80, "list": 160}


def build_prompt(kind: str, question: str, passages: list[str]) -> str:
    if kind == "factoid":
        task = "Give up to 5 possible answers, the most likely first."
    else:
        task = "Give only the names that directly answer the question."
    excerpts = "\n\n".join(f"[{i}] {text[:PASSAGE_LIMIT]}" for i, text in enumerate(passages, start=1))
    context = f"Use these excerpts:\n{excerpts}\n\n" if passages else ""
    return (
        f"{context}Question: {question}\n\n{task} "
        "Write one short name or phrase per line. No sentences, no explanations, no citations."
    )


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
    model = Llama(str(args.model), n_ctx=CONTEXT_SIZE, n_batch=1024, verbose=False, seed=42)

    results: dict[str, dict] = {}
    for condition in questions[0]["passages"]:
        started, answers, factoid, lists = time.time(), {}, [], []
        for item in questions:
            prompt = build_prompt(item["type"], item["question"], item["passages"][condition])
            reply = model.create_chat_completion(
                messages=[{"role": "user", "content": prompt}], temperature=0.0, max_tokens=MAX_TOKENS[item["type"]]
            )
            names = parse_names(reply["choices"][0]["message"]["content"])
            answers[item["id"]] = names
            if item["type"] == "factoid":
                synonyms = [name for group in item["answer"] for name in group]
                factoid.append(reciprocal_rank(names, synonyms))
            else:
                lists.append(list_f1(names[:100], item["answer"]))
        results[condition] = {
            "factoid MRR": float(np.mean(factoid)),
            "list F1": float(np.mean(lists)),
            "seconds each": (time.time() - started) / len(questions),
            "answers": answers,
        }
        print(condition, {k: round(v, 3) for k, v in results[condition].items() if k != "answers"}, flush=True)
        args.out.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
