# API keys, model routing and global configs

import os
from dotenv import load_dotenv

OFFLINE = os.getenv("ASKDATA_OFFLINE") == "1"
if not OFFLINE:
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))


def _credential(name):
    return None if OFFLINE else os.getenv(name)

# ============================================================
# provider credentials and endpoints
# ============================================================

OPENAI_API_KEY = _credential("OPENAI_API_KEY")
DEEPSEEK_API_KEY = _credential("DEEPSEEK_API_KEY")

# DeepSeek serves an OpenAI-compatible ChatCompletions API, so the SAME
# langchain ChatOpenAI client drives both providers — only the base_url and
# the key change. That is why this project needs no second SDK.
PROVIDERS = {
    "dashscope": {
        "api_key": _credential("DASHSCOPE_API_KEY"),
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "key_env_var": "DASHSCOPE_API_KEY",
    },
    "openai": {
        "api_key": OPENAI_API_KEY,
        # None = the SDK's own default endpoint
        "base_url": None,
        "key_env_var": "OPENAI_API_KEY",
    },
    "deepseek": {
        "api_key": DEEPSEEK_API_KEY,
        "base_url": "https://api.deepseek.com/v1",
        "key_env_var": "DEEPSEEK_API_KEY",
    },
}

# ============================================================
# model routing: one model per ROLE, not one model per project
# ============================================================
# The pipeline has four model-driven stages plus keyword extraction.
# Token spending is concentrated where a mistake is unrecoverable downstream:
#
#   planner    -> hardest job. Turns question + schema into the four-tuple:
#                 which database, which tables, which join key, filter before
#                 or after aggregation. If the PLAN is wrong, perfectly valid
#                 SQL still returns the wrong answer, so this gets the strong
#                 model.
#   coder      -> cheap job on purpose. By the time SQL is written, retrieval,
#                 reranking, the schema graph and the plan have already fixed
#                 the tables, the join keys and the output target. This step is
#                 constrained translation, not world-knowledge reasoning.
#   validator  -> second hardest. Reads query + schema + plan + SQL + result
#                 together and has to answer "this executed fine, but does it
#                 actually answer the question?" — a harder judgement than
#                 writing the SQL was. Strong model.
#   summarizer -> cheap. The judge has already certified the result; this only
#                 turns rows into a sentence.
#   keyword    -> cheap. The reference design explicitly wants a short prompt
#                 with no reasoning here, to keep latency down.

STRONG_MODEL = {"provider": "openai", "model": "gpt-5.6-luna"}
CHEAP_MODEL = {"provider": "deepseek", "model": "deepseek-v4-flash"}

MODEL_ROLES = {
    "keyword": CHEAP_MODEL,
    "planner": STRONG_MODEL,
    "coder": CHEAP_MODEL,
    "validator": STRONG_MODEL,
    "summarizer": CHEAP_MODEL,
}

PROVIDER_FALLBACK = os.getenv("ASKDATA_PROVIDER_FALLBACK")

# ============================================================
# database
# ============================================================
#
# Default is chinook: 11 tables / 64 fields / real row counts. 
# Override with env vars to switch back to the small DB for fast tests:
#   ASKDATA_DB_PATH=data/askdata.db ASKDATA_DB_NAME=askdata python ...
DB_PATH = os.getenv("ASKDATA_DB_PATH", "data/chinook.db")
DB_NAME = os.getenv("ASKDATA_DB_NAME", "chinook")

CHROMA_PATH = "chroma_db"
