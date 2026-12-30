# Write the parsed schema into ChromaDB as THREE separate indexes.
#
#   keyword_index -> documents = keyword_text (BM25 searches these)
#   vector_index  -> documents = vector_text  (embedded for semantic search)
#   rerank_index  -> documents = rerank_text  (full context for the cross-encoder)
#
# WHY THREE COLLECTIONS AND NOT ONE:
# they hold the same fields at three levels of detail, and they change on
# different schedules. Renaming a column touches all three; rewriting a
# business description touches vector + rerank; a month of new rows shifts
# only the statistics inside rerank_text. Splitting them keeps each level
# cheap to rebuild on its own.

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any

from config import CHROMA_PATH, DB_PATH, OPENAI_API_KEY
from backend.schema.parser import parse_db

KEYWORD_COLLECTION = "keyword_index"
VECTOR_COLLECTION = "vector_index"
RERANK_COLLECTION = "rerank_index"

ALL_COLLECTIONS = (KEYWORD_COLLECTION, VECTOR_COLLECTION, RERANK_COLLECTION)


def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_embedding_function():
    """
    The embedding model used for the vector index.

    DEV: a small local sentence-transformers model, free and offline.
    PROD: swap in OpenAI (or a Chinese model such as bge-m3 / Qwen embedding
    if the schema and questions are in Chinese — all-MiniLM-L6-v2 is
    English-only).
    """
    # openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    #     api_key=OPENAI_API_KEY,
    #     model_name="text-embedding-3-small",
    # )
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def build_metadatas(schema_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build the per-field metadata shared by all three collections.

    Scalars only — see the Chroma constraint noted at the top of this file.
    The retrievers read table_name / field_name out of here to report hits.
    """
    metadatas = []

    for entry in schema_entries:
        metadatas.append({
            "database_name": entry["database_name"],
            "table_name": entry["table_name"],
            "field_name": entry["field_name"],
            "field_type": entry["field_type"],
            "is_primary_key": entry["is_primary_key"],
            "table_summary": entry["table_summary"],
            # the human-readable one-liner, kept for display and as a
            # fallback for any caller that has not moved to rerank_text yet
            "field_description": entry["field_description"],
        })

    return metadatas


def build_index(schema_entries: List[Dict[str, Any]]) -> None:
    client = get_chroma_client()

    # full rebuild: drop whatever was there before, so switching databases
    # cannot leave stale fields from the previous one behind
    for name in ALL_COLLECTIONS:
        try:
            client.delete_collection(name)
        except Exception:
            pass

    embedding_function = get_embedding_function()

    # NOTE: all three collections get the SAME embedding function.
    # keyword_index and rerank_index never use their vectors — BM25 works on
    # raw text, and the cross-encoder scores raw text too. But Chroma always
    # embeds documents, and if we leave the function out it silently falls
    # back to its own default model, downloading and loading a SECOND model
    # for no benefit. Passing ours reuses the one already in memory.
    keyword_col = client.create_collection(
        name=KEYWORD_COLLECTION,
        embedding_function=embedding_function,
    )
    vector_col = client.create_collection(
        name=VECTOR_COLLECTION,
        embedding_function=embedding_function,
    )
    rerank_col = client.create_collection(
        name=RERANK_COLLECTION,
        embedding_function=embedding_function,
    )

    ids = []
    keyword_texts = []
    vector_texts = []
    rerank_texts = []

    for entry in schema_entries:
        ids.append(entry["field_id"])
        keyword_texts.append(entry["keyword_text"])
        vector_texts.append(entry["vector_text"])
        rerank_texts.append(entry["rerank_text"])

    metadatas = build_metadatas(schema_entries)

    keyword_col.add(ids=ids, documents=keyword_texts, metadatas=metadatas)
    vector_col.add(ids=ids, documents=vector_texts, metadatas=metadatas)
    rerank_col.add(ids=ids, documents=rerank_texts, metadatas=metadatas)

    print(f"Source database: {DB_PATH}")
    print(f"Indexed {len(ids)} fields into ChromaDB at {CHROMA_PATH}")
    print(f"  {KEYWORD_COLLECTION:15} {keyword_col.count():4} documents")
    print(f"  {VECTOR_COLLECTION:15} {vector_col.count():4} documents")
    print(f"  {RERANK_COLLECTION:15} {rerank_col.count():4} documents")

    # show the average length of each level, as a sanity check that the three
    # indexes really do hold different amounts of detail
    print("\nAverage document length per level (characters):")
    for label, texts in (
        (KEYWORD_COLLECTION, keyword_texts),
        (VECTOR_COLLECTION, vector_texts),
        (RERANK_COLLECTION, rerank_texts),
    ):
        total = 0
        for text in texts:
            total += len(text)
        average = total / len(texts)
        print(f"  {label:15} {average:6.0f}")


if __name__ == "__main__":
    entries = parse_db()
    build_index(entries)
