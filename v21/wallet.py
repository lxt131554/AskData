"""One append-only, fsynced hash chain per protocol stage. Single writer OS lock."""
from contextlib import contextmanager,closing
import json
from pathlib import Path
import os
import sqlite3
import time
from backend.paired import canonical,digest

IN_MAX,OUT_MAX=6000,512
RATES=(12,24)  # micro-CNY per input / output token
SLOTS={"A":3,"E":3,"H":8}


def cost(i,o):
    return i*RATES[0]+o*RATES[1]


def caps(stage):
    count={"pilot":28,"full":476}[stage]
    return dict(calls=count,input=count*IN_MAX,output=count*OUT_MAX,
                micro_cny=count*cost(IN_MAX,OUT_MAX),seconds=900 if stage=="pilot" else 7200)


class Stop(RuntimeError):
    pass


@contextmanager
def exclusive(folder):
    folder.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(folder/"writer.sqlite",timeout=0)) as db:
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            raise Stop("writer_busy") from None
        try:
            yield
        finally:
            db.rollback()


class Wallet:
    def __init__(self,folder,spec,resume,clock=time.time,readonly=False):
        self.clock=clock
        self.limits=spec["limits"]
        self.signature=digest(canonical(spec))
        self.path=folder/"journal.jsonl"
        self.rows=[]
        self.last="0"*64
        if resume:
            raw=self.path.read_bytes()
            if not raw.endswith(b"\n"):
                raise Stop("broken_tail")
            for line in raw.splitlines():
                try:
                    event=json.loads(line)
                    signature=event.pop("hash")
                except (KeyError,TypeError,ValueError):
                    raise Stop("invalid_journal") from None
                if event["previous"]!=self.last or digest(canonical(event))!=signature:
                    raise Stop("journal_mismatch")
                self.last=signature
                self.rows.append(event)
            if (folder/"head.sha").read_text(encoding="ascii")!=self.last:
                raise Stop("checkpoint_mismatch")
            if self.rows[0]["spec"]!=self.signature or (folder/"run.json").read_bytes()!=canonical(spec):
                raise Stop("version_or_config_drift")
            if self.rows[-1]["kind"]=="complete" and not readonly:
                raise Stop("already_complete")
        else:
            if self.path.exists() or (folder/"run.json").exists():
                raise Stop("already_started")
            with (folder/"run.json").open("xb") as f:
                f.write(canonical(spec))
                f.flush()
                os.fsync(f.fileno())
            self.append("start",spec=self.signature)
        self.deadline=self.rows[0]["time"]+self.limits["seconds"]
        self.usage()

    def append(self,kind,**data):
        event=dict(kind=kind,time=self.clock(),previous=self.last,**data)
        signature=digest(canonical(event))
        line=canonical(dict(event,hash=signature))+b"\n"
        try:
            with self.path.open("ab") as f:
                if f.write(line)!=len(line):
                    raise OSError("short write")
                f.flush()
                os.fsync(f.fileno())
            head=self.path.with_name("head.sha")
            with head.with_suffix(".tmp").open("w",encoding="ascii") as f:
                f.write(signature)
                f.flush()
                os.fsync(f.fileno())
            head.with_suffix(".tmp").replace(head)
        except OSError as error:
            # Do not let the service convert an uncertain durable write into a retry.
            raise SystemExit("Journal write failed. Inspect before restoring.") from error
        self.rows.append(event)
        self.last=signature

    def usage(self):
        totals=dict(input=0,output=0,micro_cny=0,calls=0)
        pending={}
        slots={}
        for row in self.rows:
            if row["kind"]=="reserve":
                totals["calls"]+=1
                if row["number"]!=totals["calls"]:
                    raise Stop("sequence_drift")
                slots[row["slot"]]=slots.get(row["slot"],0)+1
                pending[row["number"]]=row
                for k in ("input","output","micro_cny"):
                    totals[k]+=row[k]
            elif row["kind"]=="settle":
                original=pending.pop(row["number"],None)
                if not original:
                    raise Stop("unknown_settlement")
                for k in ("input","output","micro_cny"):
                    totals[k]+=row[k]-original[k]
            elif row["kind"]=="fatal":
                raise Stop("reconciliation_required")
        return dict(**totals,pending=list(pending),slots=slots)

    def remaining(self):
        now=self.clock()
        if now<self.rows[0]["time"] or now>=self.deadline:
            raise Stop("batch_timeout")
        return self.deadline-now

    def reserve(self,slot,role,prompt,output,timeout):
        seconds=min(self.remaining(),timeout,60)
        if seconds<=0:
            raise Stop("batch_timeout")
        used=self.usage()
        if used["slots"].get(slot,0)>=SLOTS[slot[-1]]:
            raise Stop("slot_limit")
        i=len(prompt.encode())+256
        if i>IN_MAX or not 0<output<=OUT_MAX:
            raise Stop("input_or_output_tier")
        charge=dict(calls=1,input=i,output=output,micro_cny=cost(i,output))
        for k,v in charge.items():
            if used[k]+v>self.limits[k]:
                raise Stop("limit_"+k)
        number=used["calls"]+1
        self.append("reserve",slot=slot,number=number,role=role,prompt_sha=digest(prompt.encode()),
                    timeout=seconds,**charge)
        return number,seconds

    def settle(self,number,i,o,**data):
        if type(i)!=int or type(o)!=int or i<=0 or o<0 or number not in self.usage()["pending"]:
            raise Stop("invalid_usage")
        r=next(x for x in self.rows if x["kind"]=="reserve" and x["number"]==number)
        self.append("settle",number=number,input=i,output=o,micro_cny=cost(i,o),**data)
        if i>r["input"] or o>r["output"]:
            self.append("fatal",number=number,reason="provider_overrun")
            raise Stop("provider_overrun")
