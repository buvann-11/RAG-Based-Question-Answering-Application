from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import db
from app.documents import refresh_embeddings
from app.embeddings import deserialize_vector, serialize_vector
from app.retrieval import ChunkIndex, expand_query
from eval.metrics import average_precision, list_f1, macro_f1, recall, reciprocal_rank


class NamedEmbedder:
    def __init__(self, name: str, vector: list[float]) -> None:
        self.model_name = name
        self.vector = vector

    def encode(self, texts):
        return np.array([self.vector for _ in texts], dtype=float)


class RetrievalRulesTest(unittest.TestCase):
    def test_si_inside_a_word_does_not_add_insurance_terms(self) -> None:
        question = "What is the basis of cystic fibrosis diagnosis?"
        self.assertEqual(expand_query(question), question)

    def test_insurance_terms_stay_off_for_other_documents(self) -> None:
        question = "Is the treatment covered?"
        self.assertNotEqual(expand_query(question, policy_documents=True), question)
        self.assertEqual(expand_query(question, policy_documents=False), question)

    def test_one_mention_in_a_large_collection_does_not_switch_rules_on(self) -> None:
        texts = ["The sum insured is one lakh."] + ["Gene expression study."] * 99
        index = ChunkIndex(texts, np.zeros((100, 2)), range(100))
        self.assertFalse(index.policy_documents)
        self.assertTrue(ChunkIndex(texts[:1], np.zeros((1, 2)), [1]).policy_documents)


class StaleEmbeddingTest(unittest.TestCase):
    def test_chunks_from_an_older_model_are_embedded_again(self) -> None:
        with tempfile.TemporaryDirectory() as folder, patch("app.db.DB_PATH", Path(folder) / "t.sqlite3"):
            db.init_db()
            with db.connection_scope() as connection:
                connection.execute("INSERT INTO users(id, username, password_hash, password_salt) VALUES (1,'a','b','c')")
                connection.execute(
                    "INSERT INTO documents(id, user_id, filename, source_path, mime_type) VALUES (1,1,'f','missing','t')"
                )
                connection.execute(
                    "INSERT INTO chunks(document_id, chunk_index, content, embedding) VALUES (1,0,'text',?)",
                    (serialize_vector(np.array([1.0, 0.0])),),
                )
            with patch("app.documents.get_embedder", return_value=NamedEmbedder("new", [0.0, 1.0])):
                self.assertEqual(refresh_embeddings(1), 1)
                self.assertEqual(refresh_embeddings(1), 0)
            with db.connection_scope() as connection:
                stored = connection.execute("SELECT embedding FROM chunks").fetchone()["embedding"]
            np.testing.assert_allclose(deserialize_vector(stored), [0.0, 1.0])


class MetricsTest(unittest.TestCase):
    def test_average_precision(self) -> None:
        self.assertAlmostEqual(average_precision([1, 9, 2], {1, 2}), (1 + 2 / 3) / 2)
        self.assertEqual(recall([1, 9], {1, 2}), 0.5)

    def test_always_yes_gets_a_low_macro_f1(self) -> None:
        self.assertAlmostEqual(macro_f1(["yes"] * 4, ["yes", "yes", "yes", "no"]), (6 / 7) / 2)

    def test_factoid_score_accepts_synonyms_and_rank(self) -> None:
        self.assertEqual(reciprocal_rank(["BRCA2", "tp53."], ["TP53", "p53"]), 0.5)
        self.assertEqual(reciprocal_rank(["BRCA2"], ["TP53"]), 0.0)

    def test_list_score(self) -> None:
        self.assertAlmostEqual(list_f1(["EGF", "wrong"], [["egf", "epidermal growth factor"], ["TGF"]]), 0.5)
        self.assertEqual(list_f1([], [["egf"]]), 0.0)


if __name__ == "__main__":
    unittest.main()
