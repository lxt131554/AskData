"""Component demo only. Uses no LLM, API credentials or network."""
import os,sys,json,sqlite3
from pathlib import Path
from hashlib import sha256
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P))
os.chdir(P)
for k in tuple(os.environ):
    if k.startswith(("ASKDATA_","LANGCHAIN_","LANGSMITH_")):
        del os.environ[k]
os.environ.update(ASKDATA_OFFLINE="1",ASKDATA_RETRIEVER="onnx")
from backend.schema.parser import parse_db
from backend.retrieval.search import retrieve
from backend.cot.schema_graph import build_schema_graph
from backend.sql.sql_executor import execute_sql
from backend.validation.repair_pipeline import fingerprint
from backend.core.runtime import RunContext,RunStopped
if not __debug__:raise SystemExit("Do not use -O")
db=P/"data/chinook.db"
before=sha256(db.read_bytes()).hexdigest()
fields=parse_db()
assert len(fields)==64 and len({x["table_name"] for x in fields})==11
stats={}
hits=retrieve("How many invoices had a total above the average of all invoices?",stats=stats)
assert any(f['table_name']=="Invoice" for f in hits)
print("Hybrid retrieval:",stats,[(x["table_name"],x["field_name"]) for x in hits])
# Fixed endpoints make the graph step independent of model rankings.
g=build_schema_graph([{"table_name":"Artist"},{"table_name":"Invoice"}])
assert set(g['bridge_tables'])=={'Album','Track','InvoiceLine'}
print("Bridge tables (fixed endpoints Artist, Invoice):",g['bridge_tables'])
sql="SELECT COUNT(*) FROM Invoice WHERE Total > (SELECT AVG(Total) FROM Invoice)"
r=execute_sql(sql)
assert r['success'] and r['rows']==[[179]]
print("Fixed example SQL:",sql,"=>",r['rows'])
acl={"Track":["Name"]}
assert execute_sql("SELECT Name FROM Track LIMIT 1",allowlist=acl)['success']
assert execute_sql("SELECT Composer FROM Track",allowlist=acl)['error_code']=='sql_policy'
assert execute_sql("DELETE FROM Track",allowlist=acl)['error_code']=='sql_policy'
assert execute_sql("SELECT TrackId FROM Track ORDER BY TrackId",max_rows=2)['truncated']
assert fingerprint("SELECT Name FROM Track")==fingerprint("select name from track -- test")
try:
    RunContext(max_calls=0).check_next()
except RunStopped as exc:
    assert str(exc)=="call_budget"
else:
    raise AssertionError("budget not enforced")
assert before==sha256(db.read_bytes()).hexdigest()
print("Column ACL, read-only, truncation, fingerprint, call budget and unchanged DB: OK")
