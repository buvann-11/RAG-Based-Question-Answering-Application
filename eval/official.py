"""Builds the official BioASQ 13b (2025) test in the same layout as the open sample.

Run: python -m eval.official SAMPLE_FOLDER OUT_FOLDER
Questions come from the open copy JJBauer/bioasq-14b (CC BY 2.5), abstracts from PubMed.
Afterwards use eval.search and eval.answers on OUT_FOLDER with --split test, and
eval.names on OUT_FOLDER/names.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pandas as pd

QUESTIONS_URL = "https://huggingface.co/datasets/JJBauer/bioasq-14b/resolve/main/data/{}-00000-of-00001.parquet"
PUBMED_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH = 200
PAUSE_SECONDS = 1.5
ATTEMPTS = 6


def paper_id(url: str) -> int:
    return int(re.search(r"(\d+)/?$", url)[1])


def post(url: str, fields: dict[str, str]) -> bytes:
    """PubMed sometimes answers "too many requests", so wait and try again."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, urllib.parse.urlencode(fields).encode(), timeout=60) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == ATTEMPTS:
                raise
            time.sleep(PAUSE_SECONDS * 2**attempt)
    raise RuntimeError("unreachable")


def fetch_abstracts(ids: list[int]) -> dict[int, str]:
    papers: dict[int, str] = {}
    for start in range(0, len(ids), BATCH):
        fields = {"db": "pubmed", "id": ",".join(map(str, ids[start : start + BATCH])), "retmode": "xml"}
        tree = ElementTree.fromstring(post(PUBMED_URL, fields))
        for article in tree.findall(".//PubmedArticle"):
            parts = article.findall(".//ArticleTitle") + article.findall(".//Abstract/AbstractText")
            papers[int(article.find(".//PMID").text)] = " ".join("".join(part.itertext()).strip() for part in parts)
        time.sleep(PAUSE_SECONDS)
    return papers


def expert_snippets(snippets, limit: int = 10, max_chars: int = 6000) -> list[str]:
    chosen: list[str] = []
    for snippet in snippets:
        text = snippet["text"]
        if text not in chosen and sum(map(len, chosen)) + len(text) <= max_chars:
            chosen.append(text)
        if len(chosen) == limit:
            break
    return chosen


def short_answer(row) -> str:
    return row.answer[0][0].capitalize() if row.type == "yesno" else row.ideal_answer[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    kinds = ("factoid", "list", "summary", "yesno")
    frame = pd.concat([pd.read_parquet(QUESTIONS_URL.format(kind)) for kind in kinds])
    test = frame[frame.split_13b == "test"].reset_index(drop=True)
    relevant = [sorted({paper_id(url) for url in urls}) for urls in test.documents]

    corpus_name = "text-corpus/test-00000-of-00001.parquet"
    corpus = pd.read_parquet(args.sample / corpus_name)
    corpus["id"] = corpus.id.astype(int)
    missing = sorted({i for ids in relevant for i in ids} - set(corpus.id))
    papers = fetch_abstracts(missing)
    extra = pd.DataFrame(list(papers.items()), columns=["id", "passage"])

    questions = pd.DataFrame(
        {
            "question": test.question,
            "answer": [short_answer(row) for row in test.itertuples()],
            "id": test.id,
            "relevant_passage_ids": [str(ids) for ids in relevant],
            "type": test.type,
        }
    )
    for name, table in (
        (corpus_name, pd.concat([corpus, extra])),
        ("question-answer-passages/test-00000-of-00001.parquet", questions),
    ):
        path = args.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path)
    names = [
        {
            "id": row.id, "type": row.type, "question": row.question,
            "answer": [list(group) for group in row.answer],
            "passages": {"no search": [], "expert-picked snippets": expert_snippets(row.snippets)},
        }
        for row in test.itertuples() if row.type in ("factoid", "list")
    ]
    (args.out / "names.json").write_text(json.dumps(names))
    print(f"{len(test)} questions, {len(papers)} papers added to {len(corpus)}")


if __name__ == "__main__":
    main()
