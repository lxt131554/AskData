"""Run the frozen upstream validator workflow against shared evaluation backends.

The verified source, including prompts, is compiled unchanged. Its imports are
private to one run. The only substitutions are the model and SQL adapters, the
local index in place of Chroma/CrossEncoder, and a read-only schema connection.
No upstream modules enter sys.modules, and upstream sys.path edits stay local.
"""
import builtins
import json
import marshal
import sqlite3
import sys
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile


_ROOT = Path(__file__).resolve().parents[1]
_ARCHIVE = _ROOT / "phase2/snapshots/phase1.zip"
_MANIFEST = _ROOT / "evaluation/results/manifest.json"
# Dependency order is intentional. The original executor supplies format_result
# for the upstream CLI imports, but never executes generated SQL here.
_MODULES = (
    "backend.schema.table_meta",
    "backend.schema.parser",
    "backend.retrieval.keyword_extractor",
    "backend.retrieval.hybrid_retriever",
    "backend.cot.schema_graph",
    "backend.cot.cot_generator",
    "backend.sql.sql_generator",
    "backend.sql.sql_executor",
    "backend.summary.summarizer",
    "backend.validation.repair_pipeline",
    "backend.validation.result_validator",
    "backend.validation.full_repair",
)


@lru_cache(maxsize=len(_MODULES))
def _compile(path, source):
    # Cache code only. A different byte sequence never reuses an old program.
    return compile(source, "upstream/" + path, "exec", dont_inherit=True)


def _programs():
    expected = json.loads(_MANIFEST.read_text(encoding="utf-8-sig"))["original_backend_sha256"]
    sources = {}
    with ZipFile(_ARCHIVE) as snapshot:
        for path, digest in expected.items():
            source = snapshot.read("upstream/" + path)
            if sha256(source).hexdigest() != digest:
                raise ValueError(f"Original backend SHA-256 mismatch: {path}")
            sources[path] = source
    programs = {}
    for name in _MODULES:
        path = name.replace(".", "/") + ".py"
        programs[name] = _compile(path, sources[path])
    return programs


def _read_only(db_path):
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)


def _load(programs, bindings, index=None, execute=None):
    modules = {
        **bindings,
        "sys": SimpleNamespace(path=sys.path.copy()),
        "sqlite3": SimpleNamespace(Connection=sqlite3.Connection, connect=_read_only),
        # Chroma is imported at module scope; neither Chroma body is called.
        "chromadb": SimpleNamespace(),
        "chromadb.utils": SimpleNamespace(embedding_functions=None),
    }

    def private_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in modules:
            return modules[name]
        if name.startswith("backend."):
            raise ImportError(f"Unexpected upstream import: {name}")
        return builtins.__import__(name, globals, locals, fromlist, level)

    namespace = {**vars(builtins), "__import__": private_import}
    for name, code in programs.items():
        module = ModuleType(name)
        module.__file__ = code.co_filename
        module.__builtins__ = namespace
        exec(code, vars(module))
        if name == "backend.retrieval.hybrid_retriever":
            module.get_bm25_index = lambda: index.bm25
            module.vector_search = index.vector_search
        elif name == "backend.sql.sql_executor":
            module.execute_sql = execute
        modules[name] = module
    return modules


@lru_cache(maxsize=4)
def _cached_schema(parser, meta, path, name, file_signature):
    # Like upstream's _PARSE_CACHE, avoid per-question scans of a frozen DB.
    # Store just in-process bytes (including SQLite BLOB values) so no request
    # can share mutable samples or references to a model/observer with another.
    modules = _load({"backend.schema.table_meta": meta, "backend.schema.parser": parser}, {})
    fields = modules["backend.schema.parser"].parse_db(db_path=path, db_name=name)
    return marshal.dumps(fields)


def run_original(question, index, model_factory, execute, on_schema, on_verdict):
    """Return upstream run_with_validation's result, including its failure shape.

    Pass get_local_index(), a role -> Runnable factory, and a read-only SQL
    callable. Observers see one graph per retrieval and one parsed verdict per
    judge call. Record SQL attempts in execute, since upstream can discard them.
    """
    from config import DB_NAME, DB_PATH

    programs = _programs()  # Verify everything needed before executing any of it.
    path = Path(DB_PATH).resolve()
    stat = path.stat()
    fields = marshal.loads(_cached_schema(
        programs.pop("backend.schema.parser"), programs.pop("backend.schema.table_meta"),
        path, DB_NAME, (stat.st_mtime_ns, stat.st_size),
    ))
    modules = _load(programs, {
        "backend.schema.parser": SimpleNamespace(parse_db=lambda: fields),
        "backend.core.llm": SimpleNamespace(get_llm=model_factory),
        "backend.retrieval.rerank_retriever": SimpleNamespace(rerank_by_model=index.rerank),
    }, index, execute)
    workflow = modules["backend.validation.full_repair"]
    retrieve = workflow._retrieve
    validate = workflow.validate_result

    def observe_retrieval(*args, **kwargs):
        hits = retrieve(*args, **kwargs)
        on_schema(deepcopy(workflow.build_schema_graph(hits)))
        return hits

    def observe_validation(*args, **kwargs):
        verdict = validate(*args, **kwargs)
        on_verdict(deepcopy(verdict))
        return verdict

    workflow._retrieve = observe_retrieval
    workflow.validate_result = observe_validation
    return workflow.run_with_validation(question, verbose=False)
