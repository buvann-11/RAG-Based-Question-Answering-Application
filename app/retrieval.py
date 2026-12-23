from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from . import db
from .config import RERANK_CANDIDATES, RERANK_WEIGHT, SEMANTIC_WEIGHT
from .documents import refresh_embeddings
from .embeddings import deserialize_vector, encode_query, get_embedder
from .rerank import get_reranker


TOKEN_PATTERN = re.compile(r"\b\w+\b")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "into", "is", "it", "of", "on", "or", "the", "this", "to", "what",
    "which", "who", "why", "with", "tell", "me", "about", "does", "do", "used",
    "under", "policy", "document", "uploaded",
}
APP_QUESTION_PATTERN = re.compile(r"\bhow\b.*\b(app|application|system|project|tool)\b.*\bwork")
POLICY_DOCUMENT_PATTERN = re.compile(r"\b(sum insured|hospitalization claim|the insured|policy schedule)\b", re.IGNORECASE)
MIN_POLICY_SHARE = 0.05
POLICY_INTENTS = {
    "definition": {
        "triggers": ["definition", "define", "defined", "meaning", "means", "construed"],
        "query_hints": "standard definitions specific definitions means defined shall mean shall be construed",
        "chunk_terms": ["definition", "definitions", "defined", "means", "shall mean", "shall be construed"],
        "heading_terms": ["standard definitions", "specific definitions"],
    },
    "coverage": {
        "triggers": ["covered", "coverage", "benefits", "expenses", "claim"],
        "query_hints": "benefits covered under the policy scope of cover reasonable and customary expenses",
        "chunk_terms": ["covered", "coverage", "benefits", "expenses", "reasonable", "customary"],
        "heading_terms": ["benefits covered under the policy", "scope of cover"],
    },
    "inpatient": {
        "triggers": ["in-patient", "inpatient", "hospitalization", "icu", "room rent", "nursing"],
        "query_hints": (
            "in-patient hospitalization treatment room rent boarding icu nursing surgeon "
            "anesthesia oxygen operation theatre medicines drugs diagnostic tests"
        ),
        "chunk_terms": [
            "in-patient hospitalization treatment",
            "hospitalization treatment",
            "room rent",
            "boarding",
            "icu",
            "nursing",
            "surgeon",
            "anesthesia",
            "medicines",
            "drugs",
        ],
        "heading_terms": ["in-patient hospitalization treatment", "in-patient benefits"],
    },
    "pre_hospitalization": {
        "triggers": ["pre-hospitalization", "pre hospitalization"],
        "query_hints": "pre-hospitalization immediately before hospitalized same illness injury",
        "chunk_terms": ["pre-hospitalization", "pre hospitalization"],
        "heading_terms": ["pre-hospitalization"],
    },
    "post_hospitalization": {
        "triggers": ["post-hospitalization", "post hospitalization"],
        "query_hints": "post-hospitalization immediately after discharge",
        "chunk_terms": ["post-hospitalization", "post hospitalization"],
        "heading_terms": ["post-hospitalization"],
    },
    "exclusion": {
        "triggers": ["exclusion", "excluded", "not covered", "shall not", "not payable"],
        "query_hints": "exclusions standard exclusions not covered shall not payable",
        "chunk_terms": ["exclusion", "excluded", "shall not", "not covered", "not payable"],
        "heading_terms": ["exclusions", "standard exclusions"],
    },
    "waiting_period": {
        "triggers": ["waiting period", "wait period"],
        "query_hints": "waiting period applicable waiting",
        "chunk_terms": ["waiting period", "applicable waiting"],
        "heading_terms": ["waiting period"],
    },
    "sum_insured": {
        "triggers": ["sum insured", "si"],
        "query_hints": "sum insured maximum liability",
        "chunk_terms": ["sum insured", "maximum liability"],
        "heading_terms": ["sum insured"],
    },
}


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def informative_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS and len(token) > 2]


def _matched_intents(query: str) -> list[str]:
    lowered = query.lower()
    matched: list[str] = []
    for intent_name, intent in POLICY_INTENTS.items():
        if any(re.search(rf"\b{re.escape(trigger)}s?\b", lowered) for trigger in intent["triggers"]):
            matched.append(intent_name)
    return matched


def policy_rows(contents: list[str], document_ids: Iterable[int] | None = None) -> np.ndarray:
    """Marks the chunks that come from insurance documents."""
    hits = np.array([bool(POLICY_DOCUMENT_PATTERN.search(content)) for content in contents], dtype=bool)
    if document_ids is None:
        return np.full(len(contents), bool(hits.any()))
    ids = np.asarray(list(document_ids))
    return np.isin(ids, ids[hits])


def is_policy_collection(rows: np.ndarray) -> bool:
    """Insurance rules only switch on when insurance text is a real part of the
    collection, not when one paper out of thousands mentions an insurer."""
    return bool(rows.size) and rows.mean() >= MIN_POLICY_SHARE


def expand_query(query: str, policy_documents: bool = True) -> str:
    lowered = query.lower()
    hints: list[str] = []
    if "tech stack" in lowered or ("tech" in lowered and "stack" in lowered):
        hints.extend(
            [
                "frontend backend framework tools methods libraries database vector store embedding model deployment",
                "streamlit langchain chromadb pypdfloader firebase gemini",
            ]
        )
    if APP_QUESTION_PATTERN.search(lowered):
        hints.append("pipeline retrieval embeddings chunks citations answer generation")
    for intent_name in _matched_intents(query) if policy_documents else []:
        hints.append(POLICY_INTENTS[intent_name]["query_hints"])
    return f"{query} {' '.join(hints)}".strip()


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    filename: str
    page_label: str
    content: str
    lexical_score: float
    semantic_score: float
    combined_score: float


class BM25Index:
    K1 = 1.2
    B = 0.75

    def __init__(self, documents: Iterable[str]) -> None:
        lengths = []
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for row, document in enumerate(documents):
            tokens = tokenize(document)
            lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                rows, counts = postings.setdefault(token, ([], []))
                rows.append(row)
                counts.append(count)
        self.doc_count = len(lengths)
        length_array = np.maximum(np.asarray(lengths, dtype=float), 1)
        average = max(sum(lengths) / self.doc_count, 1) if self.doc_count else 1
        self._length_penalty = self.K1 * (1 - self.B + self.B * length_array / average)
        self._postings = {
            token: (np.asarray(rows, dtype=np.int32), np.asarray(counts, dtype=np.float32))
            for token, (rows, counts) in postings.items()
        }

    def score(self, tokens: Iterable[str]) -> np.ndarray:
        scores = np.zeros(self.doc_count)
        for token in tokens:
            if token not in self._postings:
                continue
            rows, counts = self._postings[token]
            idf = math.log(1 + (self.doc_count - len(rows) + 0.5) / (len(rows) + 0.5))
            scores[rows] += idf * counts * (self.K1 + 1) / (counts + self._length_penalty[rows])
        return scores


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not values.size:
        return values
    minimum, maximum = values.min(), values.max()
    if math.isclose(minimum, maximum):
        return np.full(values.shape, 1.0 if maximum > 0 else 0.0)
    return (values - minimum) / (maximum - minimum)


class ChunkIndex:
    """Searches one collection of chunks. The app and the evaluation both use it."""

    def __init__(self, contents: list[str], vectors: np.ndarray, document_ids: Iterable[int]) -> None:
        self.contents = contents
        self.vectors = vectors
        self.bm25 = BM25Index(contents)
        self.policy_rows = policy_rows(contents, document_ids)
        self.policy_documents = is_policy_collection(self.policy_rows)

    def first_stage(
        self, query: str, query_vector: np.ndarray, semantic_weight: float = SEMANTIC_WEIGHT
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        semantic = self.vectors @ query_vector
        lexical = self.bm25.score(informative_tokens(expand_query(query, self.policy_documents)))
        combined = semantic_weight * _normalize(semantic) + (1 - semantic_weight) * _normalize(lexical)
        if self.policy_documents:
            sections, clauses = np.zeros(len(self.contents)), np.zeros(len(self.contents))
            for row in np.flatnonzero(self.policy_rows):
                sections[row] = _policy_section_score(query, self.contents[row])
                clauses[row] = _direct_clause_bonus(query, self.contents[row])
            combined = combined + 0.20 * _normalize(sections) + clauses
        return combined, lexical, semantic

    def rerank(self, query: str, order: np.ndarray, reranker, weight: float = RERANK_WEIGHT) -> np.ndarray:
        """Mix the reranker's opinion with the first-stage position."""
        relevance = _normalize(reranker.score(query, [self.contents[row] for row in order]))
        position = 1 - np.arange(len(order)) / len(order)
        return order[np.argsort(-(weight * relevance + (1 - weight) * position), kind="stable")]


def _policy_section_score(query: str, text: str) -> float:
    lowered_query = query.lower()
    lowered_text = text.lower()
    score = 0.0

    for intent_name in _matched_intents(query):
        intent = POLICY_INTENTS[intent_name]
        if any(term in lowered_text for term in intent["heading_terms"]):
            score += 1.2
        term_hits = sum(1 for term in intent["chunk_terms"] if term in lowered_text)
        score += min(term_hits * 0.35, 1.4)

    if "definition" in lowered_query and "standard definitions" in lowered_text:
        score += 0.9
    if "definition" in lowered_query and re.search(r"\b(shall mean|means|defined as|shall be construed)\b", lowered_text):
        score += 0.8

    if any(term in lowered_query for term in ["in-patient", "inpatient", "hospitalization treatment"]):
        if "in-patient hospitalization treatment" in lowered_text:
            score += 1.6
        if "section c" in lowered_text and "benefits covered under the policy" in lowered_text:
            score += 0.8

    if "exclusion" in lowered_query and "exclusions" in lowered_text:
        score += 1.4

    return score


def _direct_clause_bonus(query: str, text: str) -> float:
    lowered_query = " ".join(query.lower().split())
    lowered_text = " ".join(text.lower().split())
    bonus = 0.0

    if "pre-hospitalization" in lowered_query or "pre hospitalization" in lowered_query:
        if "pre-hospitalization" in lowered_text or "pre hospitalization" in lowered_text:
            bonus += 0.7

    if "post-hospitalization" in lowered_query or "post hospitalization" in lowered_query:
        if "post-hospitalization" in lowered_text or "post hospitalization" in lowered_text:
            bonus += 0.7

    if "in-patient hospitalization treatment" in lowered_query and "in-patient hospitalization treatment" in lowered_text:
        bonus += 0.45

    if "definition of" in lowered_query and "standard definitions" in lowered_text:
        bonus += 0.45

    if lowered_query in lowered_text and len(lowered_query) > 18:
        bonus += 0.35

    return bonus


_INDEX_CACHE: dict[tuple, tuple[list, ChunkIndex]] = {}


def _load_index(user_id: int) -> tuple[list, ChunkIndex] | None:
    with db.get_connection() as connection:
        count, newest = connection.execute(
            """
            SELECT COUNT(*), MAX(chunks.id)
            FROM chunks JOIN documents ON documents.id = chunks.document_id
            WHERE documents.user_id = ?
            """,
            (user_id,),
        ).fetchone()
        if not count:
            return None
        owner = (str(db.DB_PATH), user_id)
        key = (*owner, count, newest)
        if key not in _INDEX_CACHE:
            rows = connection.execute(
                """
                SELECT chunks.id, chunks.document_id, chunks.content, chunks.page_label,
                       chunks.embedding, documents.filename
                FROM chunks
                JOIN documents ON documents.id = chunks.document_id
                WHERE documents.user_id = ?
                ORDER BY chunks.id
                """,
                (user_id,),
            ).fetchall()
            for old_key in [item for item in _INDEX_CACHE if item[:2] == owner]:
                del _INDEX_CACHE[old_key]
            vectors = np.vstack([deserialize_vector(row["embedding"]) for row in rows])
            _INDEX_CACHE[key] = (rows, ChunkIndex(
                [row["content"] for row in rows], vectors, [row["document_id"] for row in rows]
            ))
        return _INDEX_CACHE[key]


def retrieve_chunks(user_id: int, query: str, top_k: int = 5) -> list[RetrievedChunk]:
    if refresh_embeddings(user_id):
        for key in [item for item in _INDEX_CACHE if item[:2] == (str(db.DB_PATH), user_id)]:
            del _INDEX_CACHE[key]
    loaded = _load_index(user_id)
    if loaded is None:
        return []
    rows, index = loaded

    query_vector = encode_query(get_embedder(), query)
    combined, lexical, semantic = index.first_stage(query, query_vector)
    order = np.argsort(-combined, kind="stable")[: max(top_k, RERANK_CANDIDATES)]
    reranker = get_reranker()
    if reranker.available and len(order) > 1:
        order = index.rerank(query, order, reranker)

    return [
        RetrievedChunk(
            chunk_id=rows[i]["id"],
            document_id=rows[i]["document_id"],
            filename=rows[i]["filename"],
            page_label=rows[i]["page_label"] or "?",
            content=rows[i]["content"],
            lexical_score=float(lexical[i]),
            semantic_score=float(semantic[i]),
            combined_score=float(combined[i]),
        )
        for i in order[:top_k]
    ]
