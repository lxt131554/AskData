"""Offline tests with real Chinook foreign keys, BM25 and RRF. Stub ML calls only."""
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rank_bm25 import BM25Okapi

from backend.cot.schema_graph import SchemaBudgetExceeded, build_schema_graph, format_schema_graph
from backend.retrieval.hybrid_retriever import tokenise
from backend.retrieval.search import retrieve
from backend.schema.parser import parse_db


class ChinookCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db = Path(__file__).resolve().parents[1] / "data/chinook.db"
        cls.fields = parse_db(str(db), "音乐商店", use_cache=False)

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("ASKDATA_SQL_ALLOWLIST", None)


class GraphTests(ChinookCase):
    def graph(self, *tables, **options):
        hits = [{"table_name": t} for t in tables or ("Customer", "Track")]
        return build_schema_graph(hits, fields=self.fields, **options)

    def test_hops_count_edges_and_preserve_foreign_key_direction(self):
        for opts in ({"max_hops": 2}, {"expand": False}):
            g = self.graph(**opts)
            self.assertEqual((g["bridge_tables"], g["relations"], g["budget_skipped"]), ([], [], []))
        g = self.graph("Customer", "Unknown", "Track", "Customer", max_hops=3)
        self.assertEqual(g["seed_tables"], ["Customer", "Track"])
        self.assertEqual(g["bridge_tables"], ["Invoice", "InvoiceLine"])
        self.assertEqual({(r["from_table"], r["to_table"]) for r in g["relations"]},
                         {("Invoice", "Customer"), ("InvoiceLine", "Invoice"), ("InvoiceLine", "Track")})
        self.assertEqual(self.graph("Track", "Customer")["bridge_tables"], ["InvoiceLine", "Invoice"])

    def test_shortest_path_and_stable_tie_break(self):
        # Add two parallel two-edge paths to the real three-edge Chinook path.
        bridges = [
            dict(self.fields[0], table_name=bridge, field_name=target + "Id",
                 foreign_key=dict(from_field=target + "Id", to_table=target, to_field=target + "Id"))
            for bridge in ("ZLink", "ALink") for target in ("Customer", "Track")
        ]
        self.fields = self.fields + bridges
        self.assertEqual(self.graph()["bridge_tables"], ["ALink"])
        os.environ["ASKDATA_SQL_ALLOWLIST"] = '{"ZLink":["*"],"Customer":["*"],"Track":["*"]}'
        self.assertEqual(self.graph()["bridge_tables"], ["ZLink"])

    def test_schema_budget_counts_bytes_and_keeps_whole_paths(self):
        seeds, complete = self.graph(expand=False), self.graph()
        prompt = format_schema_graph(complete)
        limit = len(prompt.encode("utf-8"))
        self.assertGreater(limit, len(prompt))
        self.assertEqual(complete["schema_bytes"], limit)
        self.assertEqual(self.graph(max_schema_tokens=limit), complete)
        below = self.graph(max_schema_tokens=limit - 1)
        self.assertEqual(format_schema_graph(below), format_schema_graph(seeds))
        self.assertEqual(below["budget_skipped"], [("Customer", "Invoice", "InvoiceLine", "Track")])
        with self.assertRaises(SchemaBudgetExceeded):
            self.graph(max_schema_tokens=seeds["schema_bytes"] - 1)

    def test_short_path_spends_budget_before_higher_ranked_long_path(self):
        seeds = ("Customer", "Track", "Artist")
        # Each path would fit in isolation. The lower-ranked Track/Artist pair
        # wins because connecting it requires only one extra table.
        limit = self.graph(*seeds, "Invoice", "InvoiceLine", expand=False)["schema_bytes"]
        self.assertLess(self.graph(*seeds, "Album", expand=False)["schema_bytes"], limit)
        g = self.graph(*seeds, max_schema_tokens=limit)
        self.assertEqual(g["bridge_tables"], ["Album"])
        self.assertEqual(g["budget_skipped"], [("Customer", "Invoice", "InvoiceLine", "Track")])

    def test_restricted_table_or_join_column_breaks_path(self):
        for policy in (
            '{"customer":["*"],"Track":["*"],"InvoiceLine":["*"]}',
            '{"customer":["FirstName"],"Track":["*"],"InvoiceLine":["*"],"Invoice":["*"]}',
            '{"customer":["*"],"Track":["*"],"InvoiceLine":["InvoiceId"],"Invoice":["*"]}',
        ):
            with self.subTest(policy=policy):
                os.environ["ASKDATA_SQL_ALLOWLIST"] = policy
                self.assertEqual(self.graph()["bridge_tables"], [])
        os.environ["ASKDATA_SQL_ALLOWLIST"] = '{"customer":["FirstName"],"invoice":["*"]}'
        g = self.graph("Track", "Customer", "Invoice")
        self.assertEqual(g["seed_tables"], ["Customer", "Invoice"])
        self.assertEqual(g["relations"], [])
        self.assertNotIn("Email", format_schema_graph(g))
        self.assertNotIn("Customer.CustomerId", format_schema_graph(g))


class SearchTests(ChinookCase):
    def setUp(self):
        super().setUp()
        metadata = [{k: f[k] for k in ("table_name", "field_name")} for f in self.fields]
        ids = [f["field_id"] for f in self.fields]
        vector = [dict(m, rank=i, field_id=fid, source="vector")
                  for i, (m, fid) in enumerate(zip(metadata, ids), 1)]
        self.index = SimpleNamespace(
            bm25=dict(bm25=BM25Okapi([tokenise(f["keyword_text"]) for f in self.fields]),
                      ids=ids, metadatas=metadata),
            vector_search=Mock(side_effect=lambda query, k: vector[:k]),
            rerank=Mock(side_effect=lambda query, items, k: items[::-1][:k]),
        )

    def test_level_bounds_and_fusion_and_rerank_budgets(self):
        for level, effective, recall, fused, kept in (
            (-1, 0, 20, 5, 4), (0, 0, 20, 5, 4), (1, 1, 40, 10, 8),
            (2, 2, 80, 20, 16), (3, 2, 80, 20, 16),
        ):
            with self.subTest(level=level):
                stats = {}
                hits = retrieve("revenue", level, index=self.index, stats=stats)
                self.assertEqual(stats["level"], effective)
                self.index.vector_search.assert_called_with("revenue", recall)
                query, candidates, k = self.index.rerank.call_args.args
                self.assertEqual((query, len(candidates), k), ("revenue", fused, kept))
                self.assertEqual(hits, candidates[::-1][:kept])
                self.assertEqual(stats["extra_terms"], 3 if effective == 2 else 0)

    def test_route_widening_increases_actual_bm25_and_vector_hits(self):
        query = "Show invoice total by customer name, track title and album"
        counts = []
        for level in (0, 1, 2):
            stats = {}
            retrieve(query, level, index=self.index, rewrite=False, stats=stats)
            counts.append(stats["keyword_hits"])
            self.assertEqual(stats["vector_hits"], 8 * 2 ** level)
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])
        retrieve(query, 2, index=self.index, rewrite=False, widen_routes=False, stats=stats)
        self.assertEqual((stats["keyword_hits"], stats["vector_hits"]), (counts[0], 8))

    def test_rewrite_adds_real_bm25_hits_only_on_second_retry(self):
        self.index.vector_search.side_effect = lambda query, k: []
        for level, rewrite, expanded in ((0, True, False), (1, True, False),
                                         (2, False, False), (2, True, True)):
            with self.subTest(level=level, rewrite=rewrite):
                hits = retrieve("Revenue", level, rewrite=rewrite, index=self.index, rerank=False)
                self.assertTrue(hits)
                columns = {(h["table_name"], h["field_name"]) for h in hits}
                self.assertEqual(("InvoiceLine", "Quantity") in columns, expanded)
                if expanded:
                    self.assertIn(("InvoiceLine", "UnitPrice"), columns)
        self.index.rerank.assert_not_called()

    def test_route_ablation_preserves_other_budgets_and_deduplicates_aliases(self):
        stats = {}
        hits = retrieve("revenue total", 2, index=self.index, stats=stats, widen_routes=False,
                        rerank=False)
        self.index.vector_search.assert_called_once_with("revenue total", 20)
        self.assertEqual((stats["extra_terms"], stats["fusion_k"], stats["rerank_k"]), (2, 40, 20))
        self.assertEqual(len(hits), 20)
        self.assertEqual([h["rrf_rank"] for h in hits], list(range(1, 21)))

    def test_zero_keywords_and_permissions_before_rerank(self):
        # Only vector hits for this query. The stub ranks Album and Artist first.
        os.environ["ASKDATA_SQL_ALLOWLIST"] = '{"aLbUm":["tITle"],"artist":["*"]}'
        stats = {}
        query = "有多少张专辑？"
        hits = retrieve(query, index=self.index, stats=stats)
        self.assertEqual((stats["keyword_hits"], stats["fusion_k"], stats["rerank_k"]), (0, 12, 6))
        self.assertEqual(stats["candidates"], 3)
        candidates = self.index.rerank.call_args.args[1]
        self.assertEqual({(c["table_name"], c["field_name"]) for c in candidates},
                         {("Album", "Title"), ("Artist", "ArtistId"), ("Artist", "Name")})
        self.assertEqual(hits, candidates[::-1])
        os.environ["ASKDATA_SQL_ALLOWLIST"] = "{}"
        self.assertEqual(retrieve(query, index=self.index, rerank=False), [])
