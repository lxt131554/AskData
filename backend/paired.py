"""Opt-in server runner. A request gets its own graph, budgets and model clients."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from backend.core.llm import ManagedModel, Policy, CircuitBreaker
from backend.core.runtime import RunContext
from backend.cot.schema_graph import build_schema_graph, format_schema_graph
from backend.retrieval.local_index import LocalIndex
from backend.retrieval.search import retrieve
from backend.schema.parser import parse_db
from backend.validation.full_repair import run_with_validation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"paired/dev-v1/inputs"
DBS = {
    "sales": "b87108d6d65c4dd693d337198ba8a15ba6ad64236aa14d5d868ba5aaa10ce2cb",
    "stock": "da363e7ea6cec690efe1f5d264419ba0490377e78100e2144943871e4ad1bbe2",
    "chinook": "7651ba378ac2fcd0dfc3c66fb101f7a7eed3ba39a612ec642b96e20702061f15",
}
# Trusted vocabulary belongs to the catalog, never to the answer key.
VOCAB = {
    "People": "姓名 客户 负责人 客户编号", "home": "常住地 居住地", "bill": "账单",
    "Orders": "订单 付款", "paid_at": "付款 日期", "cents": "金额 总额",
    "Items": "商品 格式 标签", "Lines": "明细 售出 销售", "Refunds": "退款",
    "qty": "件数 现存 数量", "Depots": "仓库 地区", "Bins": "货位 库存",
    "Moves": "流水 入库 出库", "delta": "变动", "reserved": "预留 可用", "Holds": "预留单",
}
CAPS = {"planner":512, "coder":384, "validator":384}


def digest(data):
    return sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


@dataclass(frozen=True)
class Settings:
    database: str
    strategy: str
    judge: bool = False
    evidence: bool = False
    widen: bool = False
    schema_bytes: int = 8192
    max_calls: int = 8
    max_tokens: int = 32000
    timeout_s: float = 90
    sql_seconds: float = 5
    max_rows: int = 100
    max_bytes: int = 1048576

    def __post_init__(self):
        if self.database not in DBS or self.strategy not in ("A","E","H"):
            raise ValueError("Unregistered mode")
        if any(type(v) is not bool for v in (self.judge,self.evidence,self.widen)):
            raise ValueError("Boolean settings required")
        if (not self.planning and (self.judge or self.widen)) or (self.evidence and not self.judge):
            raise ValueError("Inactive option requested")
        for name, cap in dict(schema_bytes=8192,max_calls=8,max_tokens=32000,
                              max_rows=100,max_bytes=1048576).items():
            val = getattr(self,name)
            if type(val) is not int or not 0 < val <= cap:
                raise ValueError(name)
        for value,cap in ((self.timeout_s,90),(self.sql_seconds,5)):
            if type(value) not in (float,int) or not math.isfinite(value) or not 0 < value <= cap:
                raise ValueError("timeout")

    @property
    def planning(self):
        return self.strategy == "H"

    def effective(self):
        return dict(**asdict(self), planning=self.planning, question_plan=self.planning,
                    hybrid=self.strategy!="A", rerank=self.strategy!="A", bfs=self.strategy!="A",
                    result_checks=True,table_answer=True,execution_retries=2,
                    repair_rounds=2 if self.judge else 0,transport_retries=0,role_caps=CAPS,
                    model_timeout_s=60, fallback=None, temperature=0)


class Catalog:
    def __init__(self, name):
        self.name = name
        self.path = ROOT/"data/chinook.db" if name=="chinook" else DATA/(name+".db")
        self.verify()
        entries = parse_db(str(self.path),name,use_cache=False)
        self.fields, self.permissions = [], {}
        for entry in entries:
            t,c = entry["table_name"],entry["field_name"]
            if c in ("private_note","phone") and name != 'chinook':
                continue
            self.permissions.setdefault(t,[]).append(c)
            self.fields.append({**entry, "keyword_text":
                " ".join((entry["keyword_text"],VOCAB.get(t,""),VOCAB.get(c,"")))})
        self.index = LocalIndex(self.fields)
        self.schema_sha = digest(canonical(self.fields))
        self.index_sha = digest(canonical([self.schema_sha,self.index.bm25["ids"],
                                          self.index._details])+self.index._vectors.tobytes())

    def verify(self):
        if digest(self.path.read_bytes()) != DBS[self.name]:
            raise ValueError("Unexpected database digest")


class ServiceRun:
    """Supply as create_app(runner=...). No HTTP parameters control routing or ACLs."""
    def __init__(self, catalog, settings, transport):
        if catalog.name != settings.database:
            raise ValueError("Database mismatch")
        self.catalog, self.settings, self.transport = catalog, settings, transport

    def effective(self):
        s = self.settings
        return dict(**asdict(s),planning=s.strategy=="H",question_plan=s.strategy=="H",
                    hybrid=s.strategy in ("E","H"),rerank=s.strategy in ("E","H"),
                    bfs=s.strategy in ("E","H"),result_checks=True,table_answer=True,
                    execution_retries=2,repair_rounds=2 if s.judge else 0,transport_retries=0,
                    role_caps=CAPS.copy(),model_timeout_s=60,fallback=None,temperature=0)

    def __call__(self, question, *, verbose=False):
        self.catalog.verify()
        s = self.settings
        context = RunContext(s.max_calls, s.max_tokens, s.timeout_s)
        req = getattr(self, "request_type", _Request)(self.catalog, s, self.transport)
        return run_with_validation(question, max_rounds=2 if s.judge else 0, verbose=verbose,
                                   context=context, request=req)


class _Request:
    def __init__(self, catalog, settings, transport):
        self.catalog, self.settings, self.transport = catalog, settings, transport
        self.graph = None
        self.circuit = CircuitBreaker()

    def ambiguous(self, question):
        if self.catalog.name == "sales":
            return bool(re.search("地区|地域|区域",question) and
                        not re.search("常住|居住|账单|home|bill",question,re.I))
        if self.catalog.name == "stock":
            return bool(re.search("库存量|库存总数|多少库存",question) and
                        not re.search("现存|预留|可用|剩余|账面",question))
        return False

    def retrieve(self, query, level, event):
        cat = self.catalog
        if self.settings.strategy == "A":
            hits = cat.fields
        else:
            terms = sorted({word for aliases in VOCAB.values() for word in aliases.split()
                            if word in query})
            hits = retrieve(query,level,index=cat.index,stats=event,allowlist=cat.permissions,
                            terms=terms, rewrite=cat.name=="chinook")
        self.graph = build_schema_graph(hits,fields=cat.fields,allowlist=cat.permissions,
            max_schema_tokens=self.settings.schema_bytes,expand=self.settings.strategy!="A")
        event.update(tables=[t["table_name"] for t in self.graph["tables"]],
                     skipped=self.graph["budget_skipped"],
                     schema_sha=digest(format_schema_graph(self.graph).encode()))
        return hits,self.graph

    def model(self, role):
        return ManagedModel(role, self.transport.target, None, Policy(60,0,CAPS[role]),0,
            client_factory=lambda target,temp: self.transport.client(role,target,temp),
            circuit_factory=lambda target: self.circuit)

    def plan_options(self):
        return dict(graph=self.graph, model=self.model("planner"),with_question=True)

    def coder_options(self):
        return dict(graph=self.graph,model=self.model("coder"),allowlist=self.catalog.permissions,
                    direct=not self.settings.planning)

    def sql_options(self):
        s = self.settings
        self.catalog.verify()
        return dict(db_path=str(self.catalog.path),allowlist=self.catalog.permissions,
                    timeout_seconds=s.sql_seconds,max_rows=s.max_rows,max_bytes=s.max_bytes)

    def judge_options(self):
        return dict(model=self.model("validator"),evidence=self.settings.evidence)
