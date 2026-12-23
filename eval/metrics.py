"""Search and yes/no scores, following the BioASQ Task b definitions."""
from __future__ import annotations


def average_precision(ranked: list, relevant: set, depth: int = 10) -> float:
    hits, total = 0, 0.0
    for rank, item in enumerate(ranked[:depth], start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / min(depth, len(relevant))


def recall(ranked: list, relevant: set, depth: int = 10) -> float:
    return len(set(ranked[:depth]) & relevant) / len(relevant)


def f1(predicted: list[str], actual: list[str], label: str) -> float:
    pairs = list(zip(predicted, actual))
    correct = sum(p == a == label for p, a in pairs)
    chosen = sum(p == label for p, _ in pairs)
    present = sum(a == label for _, a in pairs)
    return 2 * correct / (chosen + present) if chosen + present else 0.0


def macro_f1(predicted: list[str], actual: list[str]) -> float:
    return (f1(predicted, actual, "yes") + f1(predicted, actual, "no")) / 2


def _clean(name: str) -> str:
    return " ".join(name.lower().strip(" .\"'").split())


def _matches(candidate: str, synonyms: list[str]) -> bool:
    return _clean(candidate) in {_clean(name) for name in synonyms}


def reciprocal_rank(candidates: list[str], synonyms: list[str]) -> float:
    """BioASQ factoid score: 1 for a right first guess, 1/2 for second, up to five guesses."""
    for rank, candidate in enumerate(candidates[:5], start=1):
        if _matches(candidate, synonyms):
            return 1 / rank
    return 0.0


def list_f1(candidates: list[str], items: list[list[str]]) -> float:
    """BioASQ list score. Each correct item counts once, however it is written."""
    if not candidates:
        return 0.0
    found = sum(any(_matches(candidate, synonyms) for candidate in candidates) for synonyms in items)
    right = sum(any(_matches(candidate, synonyms) for synonyms in items) for candidate in candidates)
    precision, recall_value = right / len(candidates), found / len(items)
    return 2 * precision * recall_value / (precision + recall_value) if precision + recall_value else 0.0
