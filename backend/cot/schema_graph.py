# assemble a schema graph (involved tables' full columns + relations) for CoT.
#
# KEY DESIGN DECISION:
# the fact source is the PARSER output
# chroma metadata can't hold dicts/lists (foreign_key / sample_values),
# so rerank results only tell us WHICH tables are relevant.
# the actual table structure + join relations always come from parse_db().
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from typing import List, Dict, Any
from backend.schema.parser import parse_db

def _involved_tables(rerank_results: List[Dict[str, Any]]) -> List[str]:
    # tables the reranked fields belong to (order-preserving, de-duped)
    seen, tables = set(), []
    for i in rerank_results:
        t = i.get("table_name")
        if t and t not in seen:
            seen.add(t)
            tables.append(t)

    return tables

from collections import deque
from itertools import combinations
from backend.sql.policy import _configured_allowlist, _identifier


class SchemaBudgetExceeded(ValueError):
    pass


def _path(neighbors, start, goal, limit):
    """Bounded BFS. Tie-break equal paths by table name."""
    queue, seen = deque([(start,)]), {start}
    while queue:
        path = queue.popleft()
        if len(path) - 1 >= limit:
            continue
        for name in sorted(neighbors[path[-1]] - seen):
            if name == goal:
                return (*path, goal)
            seen.add(name)
            queue.append((*path, name))
    return ()


def build_schema_graph(rerank_results, *, expand=True, max_hops=4,
                       max_schema_tokens=8192, fields=None, allowlist=None):
    """Keep whole paths or none. UTF-8 bytes are a conservative token estimate."""
    fields = parse_db() if fields is None else fields
    allowed = _configured_allowlist(allowlist)
    if allowed is not None:
        fields = [f for f in fields if allowed.get(_identifier(f["table_name"]), set())
                  & {"*", _identifier(f["field_name"])}]
    known = {(f["table_name"], f["field_name"]) for f in fields}
    names = {t for t, _ in known}
    neighbors = {t: set() for t in names}
    usable = []
    for field in fields:
        table, fk = field["table_name"], field.get("foreign_key")
        if fk and (fk["to_table"], fk["to_field"]) not in known:
            field = {**field, "foreign_key": None}
        elif fk:
            neighbors[table].add(fk["to_table"])
            neighbors[fk["to_table"]].add(table)
        usable.append(field)
    seeds = [t for t in _involved_tables(rerank_results) if t in names]
    graph = _assemble(usable, seeds)
    def cost(g):
        return len(format_schema_graph(g).encode("utf-8"))
    if cost(graph) > max_schema_tokens:
        raise SchemaBudgetExceeded("Seed tables exceed schema budget")
    added, skipped = [], []
    # Prefer short paths, then higher-ranked endpoints. No partial paths.
    if expand:
        paths = (_path(neighbors, a, b, max_hops) for a, b in combinations(seeds, 2))
        for path in sorted(filter(bool, paths), key=len):
            extra = [t for t in path if t not in seeds and t not in added]
            if not extra:
                continue
            candidate = _assemble(usable, seeds + added + extra)
            if cost(candidate) <= max_schema_tokens:
                graph = candidate
                added.extend(extra)
            else:
                skipped.append(path)
    graph.update(seed_tables=seeds, bridge_tables=added, budget_skipped=skipped,
                 schema_bytes=cost(graph))
    return graph


def _assemble(all_fields, involved):
    tables: Dict[str, Dict[str, Any]] = {}
    relations: List[Dict[str, str]] = []
    db_name = None

    for f in all_fields:
        if f["table_name"] not in involved:
            continue

        db_name=f["database_name"]
        t = f["table_name"]
        tables.setdefault(t, {"table_name": t, "fields": []})

        tables[t]["fields"].append({
            "field_name": f["field_name"],
            "field_type": f["field_type"],
            "is_primary_key": f["is_primary_key"],
            "sample_values": f["sample_values"],
        })

        # only keep relations that connect two INVOLVED tables
        fk = f.get("foreign_key")
        if fk and fk["to_table"] in involved:
            relations.append({
                "from_table": t,
                "from_field": fk["from_field"],
                "to_table": fk["to_table"],
                "to_field": fk["to_field"],
            })

    return {
        "database_name": db_name,
        "tables": list(tables.values()),
        "relations": relations,
    }

# flatten the schema graph into a compact text block for the LLM prompt
def format_schema_graph(graph: Dict[str, Any]) -> str:
    lines = [f"Database: {graph['database_name']}"]
    for t in graph["tables"]:
        lines.append(f"Table: {t['table_name']}")
        for fld in t["fields"]:
            tags = []
            if fld["is_primary_key"]:
                tags.append("Primary key")
            
            if fld["sample_values"]:
                first_three = fld["sample_values"][:3]
                sample_strs = []
                for s in first_three:
                    sample_strs.append(str(s))
                sample = ",".join(sample_strs)
                tags.append(f"Sample: {sample}")
            
            if tags:
                tag_str = ", " + ", ".join(tags)
            else:
                tag_str = ""
            lines.append(f"  - {fld['field_name']} ({fld['field_type']}{tag_str})")
                
    if graph["relations"]:
        lines.append("Relation:")
        for r in graph["relations"]:
            lines.append(
                f"  - {r['from_table']}.{r['from_field']} -> "
                f"{r['to_table']}.{r['to_field']}"
            )
    
    return "\n".join(lines)

"""
DEV: mock rerank output so we can test schema-graph logic with zero
 heavy deps (no chroma / no rerank model). 
 
PROD: feed the real
rerank_by_model(...) results in here instead.
"""
if __name__ == "__main__":
    mock_rerank_results = [
        {"table_name": "trade_summary", "field_name": "interest_rate", "field_id": "5"},
        {"table_name": "users",         "field_name": "user_id",       "field_id": "0"},
    ]

    graph = build_schema_graph(mock_rerank_results)
    print("=== structured graph ===")
    import json
    print(json.dumps(graph, indent=2, ensure_ascii=False, default=str))
    print("\n=== formatted for LLM ===")
    print(format_schema_graph(graph))
