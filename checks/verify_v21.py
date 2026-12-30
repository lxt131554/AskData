"""Replay without overwriting the supplied receipts. Does not instantiate a live client."""
import json
import tempfile
from pathlib import Path

from v21.batch import BASE,prepare,process,check_pilot,exclusive,mock_session,checked_rows
from v21.wallet import Wallet
from v21.report import report


def main():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        with exclusive(root):
            for stage in ["pilot","full"]:
                folder=root/stage
                folder.mkdir()
                spec,cats=prepare(stage,"dry")
                if stage=="full":
                    check_pilot(root/"pilot",spec)
                with mock_session() as client:
                    receipt=process(folder,spec,cats,client)
                report(folder)
                ref=BASE/"dry"/stage
                historical=json.loads((ref/"run.json").read_bytes())
                before=checked_rows(Wallet(ref,historical,True,readonly=True))
                after=checked_rows(Wallet(folder,spec,True,readonly=True))
                assert historical["files"]==spec["files"]
                assert receipt["paid_dispatches"]==0
                for a,b in zip(before,after,strict=True):
                    assert [x["prompt_sha"] for x in a["calls"]]==[x["prompt_sha"] for x in b["calls"]]
                    for k in ("slot","raw_sql","first_sql","final_sql","exit"):
                        assert a[k]==b[k]
                old,new=[json.loads((f/"scores.json").read_bytes()) for f in [ref,folder]]
                assert new["pairs"]==old["pairs"] and new["model_scores"] is False
                print(stage,len(before),"rows verified, identical prompts, decisions and pair matrix")


if __name__=="__main__":
    main()
