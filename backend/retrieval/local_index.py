"""CPU-only, in-process retrieval for small schemas using local MiniLM weights.

No Chroma client or network access. The process holds a snapshot of parse_db()
and both sessions. Restart after changing the database or weights.
"""
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from backend.core.runtime import current_context
from backend.retrieval.hybrid_retriever import tokenise
from backend.schema.parser import parse_db


MODEL_DIR = Path(__file__).resolve().parents[2] / ".models"
BATCH_SIZE = 8
# Mirror backend.schema.indexer.build_metadatas without importing Chroma.
_METADATA = ("database_name", "table_name", "field_name", "field_type",
             "is_primary_key", "table_summary", "field_description")


class _MiniLM:
    def __init__(self, directory, max_tokens):
        model = directory / "model.onnx"
        tokenizer = directory / "tokenizer.json"
        if not model.is_file() or not tokenizer.is_file():
            raise FileNotFoundError(
                f"Missing local {directory.name} files. Run python -m evaluation.download_models."
            )
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=max_tokens, strategy="longest_first")
        # Override the embedding tokenizer's fixed 128-token padding. The mask
        # below excludes padding even when examples in a batch differ in length.
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def batches(self, examples, output_name):
        ctx = current_context()
        for start in range(0, len(examples), BATCH_SIZE):
            if ctx:
                ctx.check()
            encodings = self.tokenizer.encode_batch(examples[start:start + BATCH_SIZE])
            inputs = {
                "input_ids": np.asarray([x.ids for x in encodings], dtype=np.int64),
                "attention_mask": np.asarray([x.attention_mask for x in encodings], dtype=np.int64),
                "token_type_ids": np.asarray([x.type_ids for x in encodings], dtype=np.int64),
            }
            (output,) = self.session.run([output_name], inputs)
            if ctx:
                ctx.check()
            yield output, inputs["attention_mask"]

    def encode(self, texts):
        vectors = []
        for states, mask in self.batches(texts, "last_hidden_state"):
            weights = mask[:, :, None].astype(np.float32)
            pooled = (states * weights).sum(axis=1) / weights.sum(axis=1).clip(min=1)
            vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12))
        return np.concatenate(vectors)


class LocalIndex:
    def __init__(self, fields):
        if not fields:
            raise ValueError("Empty database schema.")
        self.bm25 = {
            "bm25": BM25Okapi([tokenise(f["keyword_text"]) for f in fields]),
            "ids": [f["field_id"] for f in fields],
            "metadatas": [{key: f[key] for key in _METADATA} for f in fields],
        }
        self._details = {f["field_id"]: f["rerank_text"] for f in fields}
        self._embedder = _MiniLM(MODEL_DIR / "embed", 256)
        self._reranker = _MiniLM(MODEL_DIR / "rerank", 512)
        self._vectors = self._embedder.encode([f["vector_text"] for f in fields])
        self._vectors.setflags(write=False)

    def vector_search(self, query, top_k):
        """Exact cosine search. Stable ties preserve the schema's field order."""
        if top_k <= 0:
            return []
        scores = self._vectors @ self._embedder.encode([query])[0]
        positions = np.argsort(-scores, kind="stable")[:top_k]
        return [
            {
                "rank": rank, "score": float(scores[i]), "source": "vector",
                "field_id": self.bm25["ids"][i], **self.bm25["metadatas"][i],
            }
            for rank, i in enumerate(positions, 1)
        ]

    def rerank(self, query, candidates, top_k=6):
        """Return raw cross-encoder logits (ranking scores, not probabilities)."""
        if not candidates or top_k <= 0:
            return []
        pairs = [(query, self._details.get(c.get("field_id"), c.get("field_description", "")))
                 for c in candidates]
        scores = np.concatenate([logits[:, 0] for logits, _ in self._reranker.batches(pairs, "logits")])
        positions = np.argsort(-scores, kind="stable")[:top_k]
        return [
            {**candidates[i], "rerank_score": float(scores[i]), "rerank_rank": rank}
            for rank, i in enumerate(positions, 1)
        ]


_index = None
_lock = Lock()


def get_local_index() -> LocalIndex:
    global _index
    with _lock:
        if _index is None:
            _index = LocalIndex(parse_db())
        return _index
