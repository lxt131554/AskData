# Stage 1 of retrieval: coarse recall from two routes, fused by rank.
#
#   keyword route (BM25)  -> exact matches on field names, table aliases and
#                            literal data values. Nails "BillingCountry".
#   vector route (embed)  -> semantic matches when the user's wording does not
#                            appear anywhere in the schema. Catches "where are
#                            our customers based" -> Country.

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import re
import math
from typing import List, Dict, Any

from rank_bm25 import BM25Okapi
from threading import Lock

from config import CHROMA_PATH

KEYWORD_COLLECTION = "keyword_index"
VECTOR_COLLECTION = "vector_index"

# ============================================================
# top-k policy
# ============================================================
#
# Top-k is set as a MULTIPLE of how many keywords the query produced, not as a fixed number. 

# stage 1 keeps ~4-6x the keyword count
FUSION_MULTIPLIER = 5
# stage 2 keeps ~2-3x the keyword count
RERANK_MULTIPLIER = 2.5

# Never return fewer than this, or a one-keyword query could not even join
# two tables.
MIN_KEPT = 4

# Used when keyword extraction returns nothing at all (e.g. a Chinese query
# hitting the English rule-based extractor). The vector route still works, so
# we fall back to a fixed budget instead of returning an empty candidate set.
NO_KEYWORD_FUSION_TOP_K = 12
NO_KEYWORD_RERANK_TOP_K = 6


def get_recall_top_k(keyword_count: int) -> int:
    """
    How many candidates EACH route pulls, per keyword.

    Fewer keywords means each one has to carry more of the recall burden, so
    we cast a wider net. Many keywords already cover the query from several
    angles, so each can afford to be narrower and bring in less noise.
    """
    if keyword_count <= 2:
        return 20

    if keyword_count <= 5:
        return 12

    return 8


def get_fusion_top_k(keyword_count: int) -> int:
    """How many candidates survive RRF and go on to the cross-encoder."""
    if keyword_count <= 0:
        return NO_KEYWORD_FUSION_TOP_K

    top_k = int(keyword_count * FUSION_MULTIPLIER)

    if top_k < MIN_KEPT:
        return MIN_KEPT

    return top_k


def get_rerank_top_k(keyword_count: int) -> int:
    """How many fields the reranker finally hands to the CoT planner."""
    if keyword_count <= 0:
        return NO_KEYWORD_RERANK_TOP_K

    top_k = math.ceil(keyword_count * RERANK_MULTIPLIER)

    if top_k < MIN_KEPT:
        return MIN_KEPT

    return top_k


# ============================================================
# collections
# ============================================================

def get_embedding_function():
    from chromadb.utils import embedding_functions
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def get_vector_collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(
        VECTOR_COLLECTION,
        embedding_function=get_embedding_function(),
    )


def get_keyword_collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(KEYWORD_COLLECTION)


# ============================================================
# BM25 keyword route
# ============================================================

def tokenise(text: str) -> List[str]:
    r"""
    Split text into lowercase word tokens.

    \w+ rather than .split() so punctuation does not fuse into a token —
    "Theodor-Heuss-Strasse 34," would otherwise index as one long word. \w is
    also Unicode-aware, so this keeps working if the schema ever holds CJK.
    """
    return re.findall(r"\w+", text.lower())


# The BM25 index is built in memory from the whole keyword collection. Without
# this cache we would re-read every document and rebuild the index on EVERY query.
_bm25_cache: Dict[str, Any] = {}
_index_lock = Lock()

def get_bm25_index() -> Dict[str, Any]:
    if _bm25_cache:
        return _bm25_cache

    collection = get_keyword_collection()
    all_docs = collection.get(include=["documents", "metadatas"])

    tokenised_docs = []
    for document in all_docs["documents"]:
        tokenised_docs.append(tokenise(document))

    with _index_lock:
        if not _bm25_cache:
            _bm25_cache.update(bm25=BM25Okapi(tokenised_docs),
                               ids=all_docs["ids"], metadatas=all_docs["metadatas"])

    return _bm25_cache

def keyword_search(keywords: List[str], top_k: int, *, index=None) -> List[Dict[str, Any]]:
    """
    Run one BM25 search per keyword and concatenate the hits.

    Searching per keyword rather than as one long query is deliberate: BM25
    scores a bag of words, so a single combined query lets one dominant term
    drown out the others. Per-keyword search gives every keyword its own
    ranked list, which is exactly what RRF is built to merge.
    """
    if index is None:
        index = get_bm25_index()
    bm25 = index["bm25"]
    doc_ids = index["ids"]
    metadatas = index["metadatas"]

    all_results = []

    for keyword in keywords:
        query_tokens = tokenise(keyword)

        if not query_tokens:
            continue

        scores = bm25.get_scores(query_tokens)

        ranked_positions = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        rank = 1
        for position in ranked_positions:
            # a zero score means the keyword shares no token with this
            # document, so it is not a hit at all
            if scores[position] <= 0:
                continue

            all_results.append({
                "rank": rank,
                "score": float(scores[position]),
                "source": "keyword",
                "keyword": keyword,
                "field_id": doc_ids[position],
                **metadatas[position],
            })
            rank += 1

    return all_results

# ============================================================
# vector route
# ============================================================

def vector_search(query: str, top_k: int) -> List[Dict[str, Any]]:
    """
    Semantic search with the FULL original query, not the keywords.

    The keywords are a lossy summary produced by another step; the raw
    question carries the phrasing and context the embedding model needs.
    """
    collection = get_vector_collection()

    # asking for more results than the collection holds makes Chroma complain
    top_k = min(top_k, collection.count())
    if top_k <= 0:
        return []

    response = collection.query(query_texts=[query], n_results=top_k)

    rows = []
    triples = zip(
        response["ids"][0],
        response["metadatas"][0],
        response["distances"][0],
    )

    for rank, (doc_id, metadata, distance) in enumerate(triples, start=1):
        rows.append({
            "rank": rank,
            "score": 1 - distance,
            "source": "vector",
            "field_id": doc_id,
            **metadata,
        })

    return rows

# ============================================================
# RRF fusion
# ============================================================

def rrf_fusion(
        keyword_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]],
        rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion:  score(field) = sum over routes of 1 / (k + rank)

    k = 60 is the conventional value. It damps the gap between adjacent top
    positions (rank 1 gives 1/61, rank 2 gives 1/62 — close together) so a
    field ranked first by one route cannot single-handedly win.
    """
    rrf_scores: Dict[str, float] = {}
    field_data: Dict[str, Dict] = {}
    match_sources: Dict[str, List[str]] = {}

    for result in keyword_results + vector_results:
        field_id = result["field_id"]
        rank = result["rank"]

        contribution = 1 / (rrf_k + rank)
        rrf_scores[field_id] = rrf_scores.get(field_id, 0) + contribution

        # keep the FIRST record we saw for a field; later duplicates describe
        # the same field, just found via a different keyword or route
        if field_id not in field_data:
            field_data[field_id] = result
            match_sources[field_id] = []

        match_sources[field_id].append(result["source"])

    sorted_ids = sorted(
        rrf_scores,
        key=lambda field_id: rrf_scores[field_id],
        reverse=True,
    )

    fused = []
    for rank, field_id in enumerate(sorted_ids, start=1):
        item = field_data[field_id].copy()
        item["rrf_score"] = rrf_scores[field_id]
        item["rrf_rank"] = rank
        item["match_sources"] = sorted(set(match_sources[field_id]))
        fused.append(item)

    return fused

# ============================================================
# entry point
# ============================================================

def hybrid_retrieve(
        query: str,
        keywords: List[str],
        final_top_k: int = None,
        *,
        recall_top_k: int = None,
        index=None,
        vector_fn=None,
) -> Dict[str, Any]:
    """
    Coarse recall: both routes, then RRF.

    Also returns the rerank budget, so the top-k policy lives in ONE place
    instead of being hard-coded at each call site.
    """
    keyword_count = len(keywords)

    if recall_top_k is None:
        recall_top_k = get_recall_top_k(keyword_count)
    rerank_top_k = get_rerank_top_k(keyword_count)

    if final_top_k is None:
        final_top_k = get_fusion_top_k(keyword_count)

    keyword_results = keyword_search(keywords, recall_top_k, index=index)
    vector_results = (vector_fn or vector_search)(query, recall_top_k)
    fused = rrf_fusion(keyword_results, vector_results)

    return {
        "results": fused[:final_top_k],
        "recall_top_k": recall_top_k,
        "fusion_top_k": final_top_k,
        "rerank_top_k": rerank_top_k,
        "keyword_hits": len(keyword_results),
        "vector_hits": len(vector_results),
        # kept under the old name so existing callers keep working
        "dynamic_top_k": recall_top_k,
    }


if __name__ == "__main__":
    from backend.retrieval.keyword_extractor import extract_keywords

    test_queries = [
        "Which countries do our customers come from?",
        "What is the total revenue per country?",
        "Which tracks are longer than 5 minutes?",
    ]

    for q in test_queries:
        keywords = extract_keywords(q)
        result = hybrid_retrieve(query=q, keywords=keywords)

        print(f"\nQuery:    {q}")
        print(f"Keywords: {keywords}")
        print(
            f"per-route top-k {result['recall_top_k']}, "
            f"keyword hits {result['keyword_hits']}, "
            f"vector hits {result['vector_hits']}, "
            f"keeping {len(result['results'])} after RRF"
        )

        for item in result["results"]:
            # pad the COMBINED label, not just the field name, or rows with
            # different table-name lengths will not line up
            label = f"{item['table_name']}.{item['field_name']}"
            print(
                f"  [{item['rrf_rank']:2}] {label:32} "
                f"rrf {item['rrf_score']:.4f}  {item['match_sources']}"
            )
