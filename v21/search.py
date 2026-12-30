"""Inspectable RRF and cross-encoder ranks. No score keys or question ids."""
from backend.paired import Catalog, ServiceRun, VOCAB, _Request, canonical, digest
from backend.retrieval.hybrid_retriever import (keyword_search,rrf_fusion,get_recall_top_k,
                                                get_fusion_top_k,get_rerank_top_k)
from backend.retrieval.keyword_extractor import extract_keywords
from backend.retrieval.local_index import LocalIndex
from backend.cot.schema_graph import build_schema_graph,format_schema_graph,SchemaBudgetExceeded

DESCRIBE = {
    "Refunds":"退款 退单 退回款项 返款 退费",
    "Orders":"订单 下单 付款 账单 交易单",
    "Moves":"流水 出入库 入库 出库 库存变动 库存异动 进出记录",
    "Holds":"预留单 占用单 锁定单",
    "Bins":"货位 库位 现存量",
    "Lines":"明细 销售行",
    "Items":"商品 格式",
    "Depots":"仓库 仓储中心",
    "People":"姓名 客户 负责人"
}


class Business(Catalog):
    def __init__(self, name):
        super().__init__(name)
        self.enrich()

    def enrich(self):
        for field in self.fields:
            info = DESCRIBE.get(field["table_name"],"")+" "+VOCAB.get(field["field_name"],"")
            for key in ("keyword_text","vector_text","rerank_text"):
                field[key] += " "+info.strip()
        self.index=LocalIndex(self.fields)
        self.schema_sha=digest(canonical(self.fields))
        self.index_sha=digest(canonical([self.schema_sha,self.index.bm25["ids"],
                                        self.index._details])+self.index._vectors.tobytes())


def ranks(rows,key):
    return [[r["table_name"],r["field_name"],round(float(r[key]),6)] for r in rows]


def search(cat,q,level,event,*,enhanced=True,budget=8192):
    terms={word for aliases in VOCAB.values() for word in aliases.split() if word in q}
    evidence={}
    if enhanced:
        for t in cat.permissions:
            for word in DESCRIBE.get(t,"").split():
                if word in q:
                    terms.add(word)
                    evidence.setdefault(t,[]).append(word)
    words=list(dict.fromkeys([*extract_keywords(q),*sorted(terms)]))
    scale=2**min(2,level)
    recall,fusion,k=[f(len(words))*scale for f in
                     (get_recall_top_k,get_fusion_top_k,get_rerank_top_k)]
    index=cat.index
    kw=keyword_search(words,recall,index=index.bm25)
    vec=index.vector_search(q,recall)
    all_hits=rrf_fusion(kw,vec)
    fused=all_hits[:fusion]
    ranked=index.rerank(q,fused,len(fused))
    hits=ranked[:k]
    graph=lambda batch: build_schema_graph(batch,fields=cat.fields,allowlist=cat.permissions,
                                            max_schema_tokens=budget)
    initial=graph(hits)
    selected=initial
    added=[]
    # At most two explicit table mentions, no fallback to all tables.
    for table in sorted(evidence,key=lambda t:(-max(map(len,evidence[t])),t)):
        if table in {t["table_name"] for t in selected["tables"]}:
            continue
        if len(added)>=2:
            break
        representative=next(f for f in cat.fields if f["table_name"]==table)
        try:
            proposed=graph([*hits,representative])
        except SchemaBudgetExceeded:
            event.setdefault("blocked",[]).append(table)
            continue
        if not set(selected["bridge_tables"]) <= {t["table_name"] for t in proposed["tables"]}:
            event.setdefault("blocked",[]).append(table)
            continue
        hits.append(representative)
        selected=proposed
        added.append(dict(table=table,reason="authorized_business_term",terms=evidence[table]))
    event.update(words=words,keyword=ranks(kw,"score"),vector=ranks(vec,"score"),
        rrf=ranks(all_hits,"rrf_score"),reranked=ranks(ranked,"rerank_score"),
        recall_k=recall,fusion_k=fusion,rerank_k=k,level=level,retained=added,
        before_retention=initial["seed_tables"],bridges=selected["bridge_tables"],
        tables=[t["table_name"] for t in selected["tables"]],schema_bytes=selected["schema_bytes"],
        skipped=selected["budget_skipped"],schema_sha=digest(format_schema_graph(selected).encode()))
    return hits,selected


class Request(_Request):
    current_attempts = None
    def model(self,role):
        from backend.core.llm import ManagedModel, Policy
        from backend.paired import CAPS
        return ManagedModel(role,self.transport.target,None,Policy(60,1,CAPS[role]),0,
            client_factory=lambda target,temp:self.transport.client(role,target,temp),
            circuit_factory=lambda target:self.circuit)

    def retrieve(self,query,level,event):
        if self.settings.strategy=="A":
            return super().retrieve(query,level,event)
        hits,self.graph=search(self.catalog,query,level,event,budget=self.settings.schema_bytes)
        return hits,self.graph


class PairedService(ServiceRun):
    request_type=Request

    def effective(self):
        return dict(super().effective(),transport_retries=1,retrieval_version="business-v2" if self.settings.strategy!="A" else "all")
