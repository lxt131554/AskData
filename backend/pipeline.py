# Legacy short CLI (no semantic judge). For the API flow use backend.validation.full_repair.
#
#   question -> keywords -> hybrid retrieve -> rerank
#            -> CoT plan -> SQL (with self-repair) -> results
#
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
from typing import Dict, Any

from backend.retrieval.keyword_extractor import extract_keywords
from backend.retrieval.search import retrieve
from backend.core.runtime import RunContext, use_context
from backend.cot.cot_generator import generate_cot
from backend.validation.repair_pipeline import run_sql_with_retry
from backend.sql.sql_executor import format_result

def run_pipeline(query: str, verbose: bool = True) -> Dict[str, Any]:
    context = RunContext(max_calls=int(os.getenv("ASKDATA_MAX_CALLS", "12")),
                         max_tokens=int(os.getenv("ASKDATA_MAX_TOKENS", "32000")),
                         timeout_s=float(os.getenv("ASKDATA_TIMEOUT_S", "90")))
    with use_context(context):
        return _run_pipeline(query, verbose)


def _run_pipeline(query, verbose):
    # keyword
    keywords = extract_keywords(query)
    if verbose:
        print(f"[1/5] keywords: {keywords}")

    stats = {}
    reranked = retrieve(query, stats=stats)
    if verbose:
        print(f"[2/5] hybrid retrieved {stats['candidates']} candidates "
              f"(top_k per route: {stats['recall_k']})")
    if verbose:
        fields = []
        for item in reranked:
            fields.append(f"{item['table_name']}.{item['field_name']}")
        print(f"[3/5] reranked top fields: {fields}")

    # cot plan
    cot = generate_cot(query, reranked)
    if verbose:
        print(f"[4/5] CoT plan: {json.dumps(cot, ensure_ascii=False)}")

    # sql self pair
    result = run_sql_with_retry(cot, reranked)
    if verbose:
        print(f"[5/5] SQL attempts: {len(result['attempts'])}")

    return {
        "query": query,
        "keywords": keywords,
        "reranked_fields": reranked,
        "cot": cot,
        "result": result,
    }

if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = sys.argv[1]
    else:
        query = "Which genre has the most tracks?"

    print(f"Query: {query}\n")
    out = run_pipeline(query)

    print("\nFinal SQL:")
    print(out["result"]["sql"])
    print("\nResult:")
    print(format_result(out["result"]))
