# Stage 2 of retrieval: re-rank the coarse candidates with a cross-encoder.
#
# the embedding model is a bi-encoder — query and document are encoded
# separately.
#
# Because the cross-encoder never averages the document, it does not suffer
# from vector dilution — so here we deliberately feed it the LONG text
# rather than the one-line summary the vector index holds.

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from typing import List, Dict, Any
from threading import Lock

from config import CHROMA_PATH

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_COLLECTION = "rerank_index"

_model = None
_load_lock = Lock()


def get_rerank_model():
    # cached in a module-level global: loading the model takes seconds, and
    # the repair loop can call this several times for a single question
    global _model

    with _load_lock:
        if _model is None:
            from sentence_transformers import CrossEncoder
            _model = CrossEncoder(RERANK_MODEL)

    return _model


def get_rerank_collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(RERANK_COLLECTION)


def get_rerank_docs(candidates: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Fetch the full rerank text for each candidate, keyed by field_id.

    The candidates come from the coarse stage and only carry the SHORT vector
    text. Scoring them with that would make this whole stage pointless — it
    would see nothing the vector search had not already seen. So we go back to
    the rerank index and pull the detailed version.
    """
    if not candidates:
        return {}

    field_ids = []
    for item in candidates:
        field_id = item.get("field_id")
        if field_id is not None:
            field_ids.append(field_id)

    if not field_ids:
        return {}

    collection = get_rerank_collection()
    fetched = collection.get(ids=field_ids, include=["documents"])

    # Chroma does NOT promise the returned rows come back in the order we
    # asked for, so build an explicit id -> text map instead of zipping the
    # response against our own candidate list by position.
    text_by_id = {}
    for field_id, document in zip(fetched["ids"], fetched["documents"]):
        text_by_id[field_id] = document

    return text_by_id


def rerank_by_model(
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 6,
) -> List[Dict[str, Any]]:
    """
    Score every candidate against the ORIGINAL user query and keep the best.

    Note it is the original query that goes in, not the extracted keywords.
    Keyword extraction is itself a model step and can drift from what the user
    meant; the rerank stage is where that drift gets corrected.
    """
    if not candidates:
        return []

    model = get_rerank_model()
    text_by_id = get_rerank_docs(candidates)

    pairs = []
    for item in candidates:
        field_id = item.get("field_id")
        detailed_text = text_by_id.get(field_id)

        if detailed_text is None:
            # index missing or out of sync with the candidates: fall back to
            # the short description rather than scoring against an empty string
            detailed_text = item.get("field_description", "")

        pairs.append((query, detailed_text))

    scores = model.predict(pairs)

    reranked = []
    for item, score in zip(candidates, scores):
        new_item = item.copy()
        new_item["rerank_score"] = float(score)
        reranked.append(new_item)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)

    kept = reranked[:top_k]
    for rank, item in enumerate(kept, start=1):
        item["rerank_rank"] = rank

    return kept


if __name__ == "__main__":
    from backend.retrieval.keyword_extractor import extract_keywords
    from backend.retrieval.hybrid_retriever import hybrid_retrieve

    test_queries = [
        "Which countries do our customers come from?",
        "What is the total revenue per country?",
        "Which tracks are longer than 5 minutes?",
    ]

    for q in test_queries:
        keywords = extract_keywords(q)
        hybrid_result = hybrid_retrieve(query=q, keywords=keywords)
        candidates = hybrid_result["results"]

        reranked = rerank_by_model(
            query=q,
            candidates=candidates,
            top_k=hybrid_result["rerank_top_k"],
        )

        print(f"\nQuery:    {q}")
        print(f"Keywords: {keywords}")
        print(f"Coarse recall: {len(candidates)} candidates -> keeping {len(reranked)}")
        for item in reranked:
            print(
                f"  [{item['rerank_rank']}] "
                f"{item['table_name']}.{item['field_name']} "
                f"(rerank {item['rerank_score']:.3f})"
            )
