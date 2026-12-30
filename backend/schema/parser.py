# Parse a SQLite database into field-level schema entries.
#
# The field is the unit of indexing: it points UP to its table (business
# meaning) and DOWN to its data (sample values, distribution), so a single
# field-level index can serve table-level and data-level questions too.
#
# Each field produces THREE different index texts, one per index level:
#
#   keyword_text -> discrete bag of words, no grammar. BM25 only counts term
#                   frequency, so we pack in every alias variant we can.
#   vector_text  -> ONE concise sentence. Embeddings mean-pool their tokens,
#                   so padding this with weakly related words dilutes the core
#                   semantics and hurts recall.
#   rerank_text  -> full multi-line dossier. A cross-encoder reads the query
#                   and the document together, so more context is strictly
#                   better, and it only ever scores a few dozen candidates.
#
# Same source data, but three different levels of compression.

import sys
import os
# no matter where we run this script,
# we want to make sure the project root is in the path for imports to work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import re
import sqlite3
from pathlib import Path
import json
from typing import List, Dict, Any, Optional

from config import DB_PATH, DB_NAME
from backend.schema.table_meta import get_table_meta

# How many distinct sample values to pull per field.
SAMPLE_LIMIT = 5

# How many high-frequency values to record for non-numeric fields.
TOP_VALUE_LIMIT = 3

# Substrings that mark a SQLite declared type as numeric.
# SQLite types are free-form text ("NUMERIC(10,2)", "INTEGER"), so we match
# on substrings rather than an exact list.
NUMERIC_TYPE_HINTS = ("INT", "REAL", "NUMERIC", "DECIMAL", "FLOAT", "DOUBLE")


# ============================================================
# small helpers
# ============================================================

def split_camel_case(name: str) -> str:
    """
    Turn an identifier into readable words.

        BillingAddress -> "Billing Address"
        InvoiceLineId  -> "Invoice Line Id"
        total_trade_count -> "total trade count"

    WHY: BM25 tokenises on whitespace, so "BillingAddress" becomes the single
    token "billingaddress" and a user asking for "billing address" never
    matches it. Indexing both forms fixes that.
    """
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    spaced = spaced.replace("_", " ")
    return spaced


def is_numeric_type(field_type: str) -> bool:
    """Decide whether a SQLite declared type holds numbers."""
    upper = field_type.upper()

    for hint in NUMERIC_TYPE_HINTS:
        if hint in upper:
            return True

    return False


def quote(identifier: str) -> str:
    """
    Wrap a table or column name in double quotes.

    WHY: chinook uses names that collide with SQL keywords or are
    case-sensitive (Track."Name", Invoice."Total"). Quoting makes the
    generated introspection SQL safe.
    """
    return '"' + identifier + '"'


# ============================================================
# reading structure out of sqlite
# ============================================================

def get_table_names(conn: sqlite3.Connection) -> List[str]:
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name;"
    )
    rows = cursor.fetchall()

    names = []
    for row in rows:
        names.append(row[0])

    return names


def get_cols(conn: sqlite3.Connection, table_name: str) -> List[Dict]:
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA table_info({quote(table_name)});")

    cols = []
    for row in cursor:
        cols.append({
            "column_id": row[0],
            "field_name": row[1],
            "field_type": row[2],
            "is_primary_key": bool(row[5]),
        })

    return cols


def get_foreign_keys(conn: sqlite3.Connection, table_name: str) -> List[Dict]:
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA foreign_key_list({quote(table_name)});")

    fks = []
    for row in cursor:
        fks.append({
            "from_field": row[3],
            "to_table": row[2],
            "to_field": row[4],
        })

    return fks


# ============================================================
# reading data-level characteristics out of sqlite
# ============================================================

def get_sample_values(
        conn: sqlite3.Connection,
        table_name: str,
        field_name: str,
        limit: int = SAMPLE_LIMIT,
) -> List[Any]:
    """
    Pull a few representative values for a field.

    NOTE: DISTINCT matters. Without it, a low-cardinality foreign key like
    PlaylistTrack.PlaylistId returns [1, 1, 1, 1, 1], which teaches the
    model nothing about the field's range.
    """
    try:
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT DISTINCT {quote(field_name)} "
            f"FROM {quote(table_name)} "
            f"WHERE {quote(field_name)} IS NOT NULL "
            f"LIMIT {limit};"
        )
        rows = cursor.fetchall()

        values = []
        for row in rows:
            values.append(row[0])

        return values
    except Exception:
        return []


def get_field_stats(
        conn: sqlite3.Connection,
        table_name: str,
        field_name: str,
        field_type: str,
) -> Dict[str, Any]:
    """
    Data-level schema: the statistical shape of a field.

    Numeric fields get a range (min / max / average) so the model can sanity
    check a filter like "> 50000". Text fields get their most frequent values
    so a question phrased with a literal ("customers in Germany") can still
    reach the right column.
    """
    stats: Dict[str, Any] = {}
    cursor = conn.cursor()

    try:
        cursor.execute(
            f"SELECT COUNT(DISTINCT {quote(field_name)}) "
            f"FROM {quote(table_name)};"
        )
        row = cursor.fetchone()
        stats["distinct_count"] = row[0]
    except Exception:
        stats["distinct_count"] = None

    if is_numeric_type(field_type):
        try:
            cursor.execute(
                f"SELECT MIN({quote(field_name)}), "
                f"       MAX({quote(field_name)}), "
                f"       AVG({quote(field_name)}) "
                f"FROM {quote(table_name)};"
            )
            row = cursor.fetchone()

            stats["min_value"] = row[0]
            stats["max_value"] = row[1]

            if row[2] is None:
                stats["avg_value"] = None
            else:
                stats["avg_value"] = round(row[2], 2)
        except Exception:
            pass

        return stats

    # non-numeric field: record which values actually show up most often
    try:
        cursor.execute(
            f"SELECT {quote(field_name)}, COUNT(*) AS hits "
            f"FROM {quote(table_name)} "
            f"WHERE {quote(field_name)} IS NOT NULL "
            f"GROUP BY {quote(field_name)} "
            f"ORDER BY hits DESC "
            f"LIMIT {TOP_VALUE_LIMIT};"
        )
        rows = cursor.fetchall()

        top_values = []
        for row in rows:
            top_values.append(str(row[0]))

        stats["top_values"] = top_values
    except Exception:
        pass

    return stats


# ============================================================
# building the three index texts
# ============================================================

def build_keyword_text(
        field_name: str,
        table_name: str,
        field_type: str,
        table_keywords: str,
        samples: List[Any],
) -> str:
    """
    LEVEL 1 - keyword index (BM25).

    A flat bag of words. Grammar is irrelevant here; coverage of alias forms
    is everything. We include both the raw identifier and its camel-case
    split, the table name and its aliases, and the sample values so that a
    question containing a literal data value can still hit this field.
    """
    parts = []

    # Add the camel-case split ONLY when it differs from the raw identifier.
    # "Total" splits to "Total", and appending both would double that term's
    # frequency, inflating this field's BM25 score for the word "total"
    # relative to fields like "BillingAddress" that genuinely do split.
    parts.append(field_name)
    readable_field = split_camel_case(field_name)
    if readable_field != field_name:
        parts.append(readable_field)

    parts.append(table_name)
    readable_table = split_camel_case(table_name)
    if readable_table != table_name:
        parts.append(readable_table)

    parts.append(field_type)

    if table_keywords:
        parts.append(table_keywords)

    for value in samples:
        parts.append(str(value))

    return " ".join(parts)


def build_vector_text(
        field_name: str,
        table_name: str,
        field_type: str,
        table_summary: str,
        samples: List[Any],
) -> str:
    """
    LEVEL 2 - vector index (embedding).

    ONE short sentence, deliberately. This is the anti-dilution level: an
    embedding averages its token vectors, so every extra weakly-related word
    shrinks the share of the tokens that actually carry the field's meaning.
    We inject only the table's business summary and at most two samples.
    """
    # Same de-duplication idea as the keyword level: only spell the field out
    # twice when the readable form actually adds something.
    readable_field = split_camel_case(field_name)
    if readable_field == field_name:
        field_label = field_name
    else:
        field_label = f"{readable_field} ({field_name})"

    text = (
        f"{field_label}, a {field_type} column "
        f"of table {table_name}. {table_summary}"
    )

    if not samples:
        return text

    preview = []
    for value in samples[:2]:
        preview.append(str(value)[:40])

    return text + " Example values: " + ", ".join(preview) + "."


def build_rerank_text(
        field_name: str,
        table_name: str,
        field_type: str,
        is_primary_key: bool,
        foreign_key: Optional[Dict],
        table_summary: str,
        samples: List[Any],
        stats: Dict[str, Any],
) -> str:
    """
    LEVEL 3 - rerank index (cross-encoder).

    The full dossier: field + table business meaning + key role + samples +
    statistical shape. No dilution concern here, because a cross-encoder
    attends over the query and the document jointly instead of squashing the
    document into one averaged vector. This is the level that lets the model
    tell Customer.Country apart from Employee.Country.
    """
    lines = []

    lines.append(f"Field: {field_name} ({split_camel_case(field_name)})")
    lines.append(f"Table: {table_name} - {table_summary}")
    lines.append(f"Data type: {field_type}")

    if is_primary_key:
        lines.append("Key role: primary key, uniquely identifies a row.")

    if foreign_key is not None:
        lines.append(
            f"Key role: foreign key joining to "
            f"{foreign_key['to_table']}.{foreign_key['to_field']}."
        )

    if samples:
        sample_strs = []
        for value in samples:
            sample_strs.append(str(value)[:60])
        lines.append("Sample values: " + ", ".join(sample_strs))

    if stats.get("distinct_count") is not None:
        lines.append(f"Distinct values: {stats['distinct_count']}")

    if stats.get("min_value") is not None:
        lines.append(
            f"Value range: {stats['min_value']} to {stats['max_value']} "
            f"(average {stats['avg_value']})"
        )

    if stats.get("top_values"):
        lines.append("Most frequent values: " + ", ".join(stats["top_values"]))

    return "\n".join(lines)


# ============================================================
# main entry point
# ============================================================

# parse_db() runs ~2 queries per field (samples + stats), and some chinook
# tables have thousands of rows. schema_graph.build_schema_graph() calls it on
# every CoT and every SQL generation, so without a cache one question would
# re-scan the whole database several times.
_PARSE_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def parse_db(
        db_path: str = DB_PATH,
        db_name: str = DB_NAME,
        use_cache: bool = True,
) -> List[Dict[str, Any]]:
    """
    Parse the entire database into a list of field-level schema entries.

    Each entry carries the field's structure, its data characteristics, and
    the three index texts built from them.
    """
    cache_key = f"{db_path}::{db_name}"

    if use_cache and cache_key in _PARSE_CACHE:
        return _PARSE_CACHE[cache_key]

    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    tables = get_table_names(conn)

    schema_entries = []
    fid = 0

    for table_name in tables:
        cols = get_cols(conn, table_name)
        fks = get_foreign_keys(conn, table_name)

        # index the foreign keys by their source field for quick lookup
        fk_map = {}
        for fk in fks:
            fk_map[fk["from_field"]] = fk

        table_meta = get_table_meta(table_name)
        table_summary = table_meta["summary"]
        table_keywords = table_meta["keywords"]

        for col in cols:
            field_name = col["field_name"]
            field_type = col["field_type"]
            is_primary_key = col["is_primary_key"]
            foreign_key = fk_map.get(field_name)

            samples = get_sample_values(conn, table_name, field_name)
            stats = get_field_stats(conn, table_name, field_name, field_type)

            keyword_text = build_keyword_text(
                field_name=field_name,
                table_name=table_name,
                field_type=field_type,
                table_keywords=table_keywords,
                samples=samples,
            )

            vector_text = build_vector_text(
                field_name=field_name,
                table_name=table_name,
                field_type=field_type,
                table_summary=table_summary,
                samples=samples,
            )

            rerank_text = build_rerank_text(
                field_name=field_name,
                table_name=table_name,
                field_type=field_type,
                is_primary_key=is_primary_key,
                foreign_key=foreign_key,
                table_summary=table_summary,
                samples=samples,
                stats=stats,
            )

            schema_entries.append({
                "field_id": str(fid),
                "database_name": db_name,
                "table_name": table_name,
                "field_name": field_name,
                "field_type": field_type,
                "is_primary_key": is_primary_key,
                "foreign_key": foreign_key,
                "sample_values": samples,
                "field_stats": stats,
                "table_summary": table_summary,

                # the three index levels
                "keyword_text": keyword_text,
                "vector_text": vector_text,
                "rerank_text": rerank_text,

                # kept as the human-readable one-liner; same content as
                # vector_text, so anything still reading this key keeps working
                "field_description": vector_text,
            })

            fid += 1

    conn.close()

    if use_cache:
        _PARSE_CACHE[cache_key] = schema_entries

    return schema_entries


if __name__ == "__main__":
    entries = parse_db()

    tables_seen = set()
    for entry in entries:
        tables_seen.add(entry["table_name"])

    print(f"Database: {DB_PATH}")
    print(f"Parsed {len(entries)} fields across {len(tables_seen)} tables\n")

    # show the three index levels for one interesting field, so the
    # difference between them is visible at a glance
    demo = None
    for entry in entries:
        if entry["table_name"] == "Invoice" and entry["field_name"] == "Total":
            demo = entry
            break

    if demo is None:
        demo = entries[0]

    print("=" * 60)
    print(f"THREE INDEX LEVELS FOR {demo['table_name']}.{demo['field_name']}")
    print("=" * 60)
    print("\n--- LEVEL 1 keyword_text (BM25) ---")
    print(demo["keyword_text"])
    print("\n--- LEVEL 2 vector_text (embedding) ---")
    print(demo["vector_text"])
    print("\n--- LEVEL 3 rerank_text (cross-encoder) ---")
    print(demo["rerank_text"])
