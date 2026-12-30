"""Shared widening policy for Chroma and the optional in-memory ONNX index."""
import os
from backend.retrieval.keyword_extractor import extract_keywords
from backend.retrieval.hybrid_retriever import (
    get_recall_top_k, get_fusion_top_k, get_rerank_top_k, hybrid_retrieve,
)
from backend.retrieval.rerank_retriever import rerank_by_model
from backend.sql.policy import _configured_allowlist, _identifier

# Use business vocabulary only on the second explicit retrieval failure.
ALIASES = {
    "revenue": "total quantity price", "sales": "invoice sold",
    "sold": "quantity invoice", "songs": "track", "song": "track",
    "spending": "total invoice", "purchased": "invoice customer",
    "duration": "milliseconds", "length": "milliseconds",
    "artist": "album", "artists": "album", "format": "media",
}


def retrieve(query, level=0, *, index=None, widen_routes=True, rerank=True,
             rewrite=True, stats=None, allowlist=None, terms=()):
    if index is None and os.getenv("ASKDATA_RETRIEVER", "chroma") == "onnx":
        from backend.retrieval.local_index import get_local_index
        index = get_local_index()
    words = list(dict.fromkeys([*extract_keywords(query), *terms]))
    n = len(words)
    level = min(2, max(0, level))
    if level == 2 and rewrite:
        aliases = [term for word in words for term in ALIASES.get(word, "").split()]
        words = list(dict.fromkeys(words + aliases[:8]))
    factor = 2 ** level
    recall = get_recall_top_k(n) * (factor if widen_routes else 1)
    fusion = get_fusion_top_k(n) * factor
    keep = get_rerank_top_k(n) * factor
    batch = hybrid_retrieve(query, words, fusion, recall_top_k=recall,
                            index=index.bm25 if index else None,
                            vector_fn=index.vector_search if index else None)
    candidates = batch["results"]
    allowed = _configured_allowlist(allowlist)
    if allowed is not None:
        candidates = [f for f in candidates if allowed.get(_identifier(f["table_name"]), set())
                      & {"*", _identifier(f["field_name"])}]
    if stats is not None:
        stats.update(level=level, recall_k=recall, fusion_k=fusion, rerank_k=keep,
                     keyword_hits=batch["keyword_hits"], vector_hits=batch["vector_hits"],
                     candidates=len(candidates), extra_terms=len(words) - n)
    if not rerank:
        return candidates[:keep]
    return (index.rerank if index else rerank_by_model)(query, candidates, keep)
