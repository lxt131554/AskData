"""Control recall depth, compare equal numbers of extra tables, pair by question."""
from math import comb
from statistics import mean
from backend.retrieval.hybrid_retriever import keyword_search, rrf_fusion
from backend.retrieval.local_index import get_local_index
from backend.retrieval.keyword_extractor import extract_keywords
from backend.schema.parser import parse_db
from evaluation.common import cases, save
from evaluation.retrieval import score, aggregate


def exact_probability(remaining, missing, draws):
    """Uniform sample without replacement, independent of table names and links."""
    if draws < missing:
        return 0.0
    return comb(remaining - missing, draws - missing) / comb(remaining, draws)


def run():
    data, index = cases(), get_local_index()
    universe = {f["table_name"] for f in parse_db()}
    rows = []
    for case in data:
        q = case["question"]
        bm = keyword_search(extract_keywords(q), 20, index=index.bm25)
        vec = index.vector_search(q, 20)
        fused = rrf_fusion(bm, vec)[:40]
        reranked = index.rerank(q, fused, 8)
        variants = {"bm25": rrf_fusion(bm, [])[:8], "vector": vec[:8],
                    "rrf": fused[:8], "rerank": reranked, "rerank_bfs": reranked}
        scored = {k: score(case, v, k == "rerank_bfs") for k, v in variants.items()}
        remaining = len(universe - {f["table_name"] for f in reranked})
        missing = len(scored["rerank"]["missing"])
        draws = len(scored["rerank_bfs"]["added"])
        rows.append(dict(id=case["id"], n_tables=len(case["tables"]), scores=scored,
                         remaining=remaining, missing=missing, draws=draws,
                         chance_complete=exact_probability(remaining, missing, draws)))
    summary = dict(split="test", route_depth=20, pool_limit=40, field_limit=8,
                   random="Exact expected count when adding the same number of distinct non-seed tables uniformly without replacement. No byte matching.")
    for group, subset in [("all", rows), ("multihop", [r for r in rows if r["n_tables"] >= 3])]:
        stats = {key: aggregate([r["scores"][key] for r in subset]) for key in rows[0]["scores"]}
        stats["random_expected_all_tables"] = round(sum(r["chance_complete"] for r in subset), 6)
        stats["mean_tables_added"] = round(mean(r["draws"] for r in subset), 3)
        stats["short_lists"] = {key: sum(r["scores"][key]["k"] < 8 for r in subset)
                                for key in rows[0]["scores"]}
        summary[group] = stats
    save("controls_test_details.json", rows)
    save("controls_test.json", summary)
    print(summary)


if __name__ == "__main__":
    run()

