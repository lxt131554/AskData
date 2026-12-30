# Table-level schema: the business meaning of each table.
#
# TWO FIELDS PER TABLE, ON PURPOSE:
#   summary  -> one natural-language sentence, feeds the VECTOR index
#               (semantic matching; kept short to avoid vector dilution)
#   keywords -> a discrete bag of synonyms / aliases, feeds the KEYWORD index
#               (BM25 exact matching; word order and grammar do not matter)
#
# Same source of truth, different processing per index.

from typing import Dict

TABLE_META: Dict[str, Dict[str, str]] = {
    # ---------------- chinook: music catalogue ----------------
    "Artist": {
        "summary": (
            "Recording artists and bands. Top of the music catalogue "
            "hierarchy: artist owns albums, albums own tracks."
        ),
        "keywords": "artist artists band bands musician performer singer group act",
    },
    "Album": {
        "summary": (
            "Music albums released by artists. Each album belongs to exactly "
            "one artist and groups the tracks recorded on it."
        ),
        "keywords": "album albums record records release releases LP title discography",
    },
    "Track": {
        "summary": (
            "Individual songs in the catalogue. Each track has a play length, "
            "file size and sale price, and belongs to an album, a genre and a "
            "media type."
        ),
        "keywords": (
            "track tracks song songs tune recording title composer writer "
            "duration length playtime runtime size price"
        ),
    },
    "Genre": {
        "summary": (
            "Music genres used to classify tracks, for example Rock, Jazz, "
            "Metal or Latin."
        ),
        "keywords": "genre genres style styles category categories music type classification rock jazz",
    },
    "MediaType": {
        "summary": (
            "Audio file formats a track can be stored in, for example MPEG "
            "audio file or AAC audio file."
        ),
        "keywords": "media type format formats file type encoding codec audio mpeg aac protected",
    },
    "Playlist": {
        "summary": (
            "Named playlists that group tracks together, for example Music "
            "or 90's Music."
        ),
        "keywords": "playlist playlists collection compilation mix mixtape list",
    },
    "PlaylistTrack": {
        "summary": (
            "Link table connecting playlists to the tracks they contain. It "
            "holds no data of its own beyond the two keys."
        ),
        "keywords": "playlist track membership link junction bridge mapping association contains belongs",
    },
    # ---------------- chinook: sales side ----------------
    "Customer": {
        "summary": (
            "Customers of the music store, with their contact details, "
            "billing location and the support employee assigned to them."
        ),
        "keywords": (
            "customer customers client clients buyer buyers purchaser account "
            "contact email phone fax company city state country postcode"
        ),
    },
    "Employee": {
        "summary": (
            "Staff of the store. An employee can be a sales support "
            "representative assigned to customers, and reports to another "
            "employee as their manager."
        ),
        "keywords": (
            "employee employees staff worker personnel sales representative "
            "rep agent manager supervisor boss job title hire date birth date"
        ),
    },
    "Invoice": {
        "summary": (
            "Sales invoices. One invoice is one purchase made by a customer "
            "on a date, with a billing address and the total amount charged."
        ),
        "keywords": (
            "invoice invoices order orders sale sales purchase purchases bill "
            "receipt transaction total amount revenue spend date billing"
        ),
    },
    "InvoiceLine": {
        "summary": (
            "Line items of each invoice. One row is one track sold on one "
            "invoice, with its unit price and the quantity bought."
        ),
        "keywords": (
            "invoice line line item line items order detail order line "
            "unit price quantity units sold copies"
        ),
    },

    # ---------------- askdata: the small demo database ----------------
    # Kept so switching DB_PATH back to data/askdata.db still has semantics.
    "users": {
        "summary": "Basic user profile information: identity, name and age.",
        "keywords": "user users person people account age name identity",
    },
    "trade_summary": {
        "summary": (
            "Per-user trading summary: how many trades a user has made in "
            "total and the annual interest rate that applies to them."
        ),
        "keywords": (
            "trade trades trading transaction count total interest rate "
            "annual yield return activity"
        ),
    },
}

# Used when a table has no hand-written description yet. We deliberately do
# NOT invent a business meaning here — an honest placeholder is better than a
# fabricated one, because the LLM would otherwise treat a guess as fact.
FALLBACK_SUMMARY = (
    "Table {table_name}. No business description has been written for this "
    "table yet."
)


def get_table_meta(table_name: str) -> Dict[str, str]:
    """
    Look up the business description of a table.

    Falls back to a neutral placeholder for tables that have not been
    documented, so parsing never crashes on an unknown database.
    """
    if table_name in TABLE_META:
        return TABLE_META[table_name]

    return {
        "summary": FALLBACK_SUMMARY.format(table_name=table_name),
        # Left empty on purpose: parser.py always adds the table name (and its
        # camel-case split) to the keyword text itself, so we would only be
        # duplicating it here.
        "keywords": "",
    }


if __name__ == "__main__":
    print(f"Documented tables: {len(TABLE_META)}")
    for name in TABLE_META:
        meta = get_table_meta(name)
        print(f"\n{name}")
        print(f"  summary : {meta['summary']}")
        print(f"  keywords: {meta['keywords']}")

    print("\n--- fallback behaviour for an undocumented table ---")
    print(get_table_meta("SomeTableNobodyDocumented"))
