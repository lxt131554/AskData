"""Smoke tests for the real, pre-downloaded ONNX models. Never downloads files."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.core.runtime import RunContext, RunStopped, use_context
from backend.retrieval.hybrid_retriever import hybrid_retrieve
from backend.retrieval.local_index import MODEL_DIR, get_local_index
from config import DB_PATH


ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Which countries do our customers come from?"
HAS_ASSETS = all((MODEL_DIR / kind / file).is_file()
                 for kind in ("embed", "rerank") for file in ("model.onnx", "tokenizer.json"))


@unittest.skipUnless(HAS_ASSETS, "Download local ONNX models for the CPU smoke tests.")
@unittest.skipUnless(Path(DB_PATH).resolve() == ROOT / "data/chinook.db", "Chinook snapshot required.")
class LocalIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ThreadPoolExecutor(max_workers=3) as pool:
            cls.instances = list(pool.map(lambda _: get_local_index(), range(3)))
        cls.index = cls.instances[0]

    def test_singleton_and_reuse(self):
        self.assertTrue(all(instance is self.index for instance in self.instances))
        with patch("backend.retrieval.local_index.parse_db") as parser:
            self.assertIs(self.index, get_local_index())
            parser.assert_not_called()
        self.assertEqual(len(set(self.index.bm25["ids"])), 64)
        self.assertEqual(len(self.index.bm25["metadatas"]), 64)
        self.assertEqual(self.index._vectors.shape, (64, 384))
        np.testing.assert_allclose(np.linalg.norm(self.index._vectors, axis=1), 1, atol=1e-6)

    def test_padding_and_exact_cosine(self):
        padded = self.index._embedder.encode([QUESTION, "a much longer text " * 70])
        single = self.index._embedder.encode([QUESTION])[0]
        np.testing.assert_allclose(single, padded[0], atol=1e-5)
        scores = self.index._vectors @ single
        hits = self.index.vector_search(QUESTION, 1000)
        self.assertEqual(len(hits), 64)
        self.assertEqual([h["rank"] for h in hits], list(range(1, 65)))
        self.assertEqual([h["field_id"] for h in hits],
                         [self.index.bm25["ids"][i] for i in np.argsort(-scores, kind="stable")])
        self.assertEqual(self.index.vector_search(QUESTION, 0), [])

    def test_hybrid_and_batched_cross_encoder(self):
        result = hybrid_retrieve(QUESTION, ["customers", "countries"], index=self.index.bm25,
                                 vector_fn=self.index.vector_search, final_top_k=10)
        self.assertGreater(result["keyword_hits"], 0)
        self.assertEqual(result["vector_hits"], 20)
        candidates = result["results"]
        self.assertGreater(len(candidates), 8)
        kept = self.index.rerank(QUESTION, candidates, 4)
        self.assertEqual([h["rerank_rank"] for h in kept], [1, 2, 3, 4])
        self.assertEqual((kept[0]["table_name"], kept[0]["field_name"]), ("Customer", "Country"))
        scores = [h["rerank_score"] for h in kept]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertNotIn("rerank_score", candidates[0])
        self.assertEqual(self.index.rerank(QUESTION, []), [])
        self.assertEqual(self.index.rerank(QUESTION, candidates, 0), [])
        json.dumps(kept, allow_nan=False)

    def test_concurrent_inference_and_budget(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            copies = list(pool.map(lambda _: self.index.vector_search(QUESTION, 5), range(3)))
        self.assertEqual(copies[0], copies[1])
        self.assertEqual(copies[0], copies[2])
        with use_context(RunContext(timeout_s=0)), self.assertRaises(RunStopped):
            self.index.rerank(QUESTION, copies[0])


if __name__ == "__main__":
    unittest.main()
