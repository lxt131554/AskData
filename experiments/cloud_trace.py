"""Rebuild each observed prompt using only frozen questions, local retrieval and recorded responses."""
from collections import Counter
from hashlib import sha256
import json
import os
from unittest.mock import patch

from phase2.bench import QUESTION_HASH, rows
from phase2.prepare import P, ROOT, digest, verify

CLOUD = ROOT / "evidence/dashscope"
OUT = ROOT / "evidence/cloud_review/trace"
BATCHES = ("voucher_01", "roles_01", "core_01", "bfs_01")


class Recorded:
    """A deterministic in-memory substitute at the provider boundary."""
    def __init__(self, calls):
        self.calls, self.i = calls, 0
        self.failed = False

    def client(self, *args):
        return self

    def __call__(self, call):
        # Invoked by Observe just before a dispatch. Never create a Wallet or a network client.
        self.failed = True
        saved = self.calls[self.i]
        for key in ("role", "prompt_sha", "prompt_bytes", "limit"):
            if saved[key] != call[key]:
                raise ValueError("mismatch at call %d: %s" % (saved["global_number"], key))
        call["global_number"] = saved["global_number"]
        self.failed = False

    def settle(self, call):
        pass

    def invoke(self, input, config=None, **kwargs):
        from langchain_core.messages import AIMessage
        old = self.calls[self.i]
        if kwargs["temperature"] != 0 or kwargs["extra_body"].get("enable_thinking") is not False:
            raise ValueError("Unexpected dispatch")
        if old.get("error") and old.get("http_status") is None:
            # Verify the outbound prompt, then reproduce the terminal failure without any network action.
            # The timing and the failed transport itself cannot be replayed.
            self.i += 1
            raise RuntimeError("recorded transport failure")
        if old.get("http_status") != 200:
            raise ValueError("Unexpected response")
        self.i += 1
        a, b = old["input_tokens"], old["output_tokens"]
        return AIMessage(content=old["content"], usage_metadata=dict(input_tokens=a, output_tokens=b,
                         total_tokens=a+b), response_metadata={"finish_reason": old["finish"],
                                                              "model_name": old["model"]})


def replay(raw, question, index):
    from phase2.pipeline import Request, llm
    responses = Recorded(raw["calls"])
    with patch.object(llm, "_client", responses.client):
        result = Request(("dashscope", "deepseek-v4-pro"), raw["group"], index, responses).measure(question)
    if responses.failed or responses.i != len(raw["calls"]):
        raise ValueError(f'{raw["id"]}/{raw["group"]} {responses.i} of {len(raw["calls"])} prompts')
    fields = ("schemas", "attempts", "success", "exit")
    differences = [key for key in fields if raw[key] != result[key]]
    if differences:
        raise ValueError(f'{raw["id"]}/{raw["group"]} replay mismatch {differences}')
    return dict(id=raw["id"], group=raw["group"], calls=responses.i, differences=differences,
                simulated_failures=[x["global_number"] for x in raw["calls"] if x.get("error")],
                numbers=[x["global_number"] for x in raw["calls"]],
                question_sha=sha256(question.encode()).hexdigest())


def main(batches=BATCHES, *, preview=False):
    os.environ.update(ASKDATA_RETRIEVER="onnx", ASKDATA_PROVIDER="dashscope",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING="false", ASKDATA_RESULT_CHECKS="0",
                      ASKDATA_QUESTION_PLAN="0", ASKDATA_TABLE_ANSWER="0",
                      ASKDATA_PLAN_WIDEN="0", ASKDATA_JUDGE_EVIDENCE="0")
    os.environ.pop("ASKDATA_LOCAL_MODEL", None)
    from backend.retrieval.local_index import get_local_index
    from phase2.compare import align
    verify(inputs_only=True)
    index = get_local_index()
    audits, batches_checked = [], {}
    for name in batches:
        folder = CLOUD/name
        meta = json.loads((folder/"run.json").read_text(encoding="utf8"))
        qfile = P/(meta["split"] + ".jsonl")
        if digest(qfile) != QUESTION_HASH[meta["split"]]:
            raise ValueError("Projection changed")
        questions = rows(qfile)
        if any(set(q) != {"id", "question"} for q in questions):
            raise ValueError("Unexpected projection fields")
        if [q["id"] for q in questions[:len(meta["ids"])]] != meta["ids"]:
            raise ValueError("Unexpected question order")
        questions = {q["id"]:q["question"] for q in questions}
        records = rows(folder/"raw.jsonl")
        if not preview:
            align(folder, meta, records)
        batches_checked[name] = dict(projection=qfile.relative_to(ROOT).as_posix(),
            actual_sha=digest(qfile), logged_sha=meta["projection"], inference=meta["version"],
            records=len(records), prompts=sum(len(r["calls"]) for r in records))
        for r in records:
            audits.append(dict(batch=name, **replay(r,questions[r["id"]],index)))
    stats = dict(batches=batches_checked, records=len(audits), prompts=sum(a["calls"] for a in audits),
                 simulated_failures=[n for r in audits for n in r["simulated_failures"]],
                 differences=dict(Counter(k for a in audits for k in a["differences"])))
    print(stats["records"], stats["prompts"], stats["differences"])
    if not preview:
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT/"summary.json").write_text(json.dumps(stats, indent=2)+"\n",encoding="utf8")
        (OUT/"questions.jsonl").write_text("".join(json.dumps(a)+"\n" for a in audits),encoding="utf8")


if __name__ == "__main__":
    main()
