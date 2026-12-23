from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "offline_qa.sqlite3"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge models expect this prefix on questions, never on passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 30
RERANK_WEIGHT = 0.5
SEMANTIC_WEIGHT = 0.5
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MAX_CITATIONS = 5

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
