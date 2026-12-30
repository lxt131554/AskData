"""Launch the existing AskData application with local assets only (Windows)."""
import json, os, shutil, socket, subprocess, sys, time, webbrowser
from pathlib import Path
from hashlib import sha256
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import URLError, HTTPError
from importlib.util import find_spec

ROOT=Path(__file__).resolve().parent
API="http://127.0.0.1:8001"
WEB="http://127.0.0.1:5173"
OLLAMA="http://127.0.0.1:11436"
MODEL="llama3:8b"
LOCAL=build_opener(ProxyHandler({}))
QUESTION="How many invoices had a total above the average of all invoices?"
DB_SHA="7651ba378ac2fcd0dfc3c66fb101f7a7eed3ba39a612ec642b96e20702061f15"

def get(url,timeout=3):
    with LOCAL.open(url,timeout=timeout) as res:
        return res.read()

def port_busy(port):
    with socket.socket() as sock:
        sock.settimeout(.4)
        return sock.connect_ex(("127.0.0.1",port))==0

def contain_server(proc):
    """Keep only our Ollama server and its future runners in a Windows job."""
    import ctypes as c
    from ctypes import wintypes as w
    class Limits(c.Structure):
        _fields_=[("cpu",c.c_longlong*2),("flags",w.DWORD),("minimum",c.c_size_t),
                  ("maximum",c.c_size_t),("active",w.DWORD),("mask",c.c_size_t),
                  ("priority",w.DWORD),("schedule",w.DWORD)]
    class Extended(c.Structure):
        _fields_=[("basic",Limits),("io",c.c_uint64*6),("memory",c.c_size_t*4)]
    kernel=c.WinDLL("kernel32",use_last_error=True)
    kernel.CreateJobObjectW.restype=w.HANDLE
    kernel.CloseHandle.argtypes=[w.HANDLE]
    kernel.SetInformationJobObject.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD]
    kernel.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    job=kernel.CreateJobObjectW(None,None)
    if not job:
        raise c.WinError(c.get_last_error())
    info=Extended()
    info.basic.flags=0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (kernel.SetInformationJobObject(job,9,c.byref(info),c.sizeof(info))
            and kernel.AssignProcessToJobObject(job,int(proc._handle))):
        error=c.get_last_error()
        kernel.CloseHandle(job)
        raise c.WinError(error)
    return lambda:kernel.CloseHandle(job)

def wait_url(proc,url,seconds=45):
    for _ in range(seconds*4):
        if proc.poll() is not None:
            raise RuntimeError("Service exited before ready: "+url)
        try:
            return get(url)
        except (URLError,TimeoutError):
            time.sleep(.25)
    raise RuntimeError("Service did not become ready: "+url)

def smoke():
    assert json.loads(get(API+"/health"))=={"status":"ok"}
    page=get(WEB).decode()
    import re
    asset=re.search(r'src="(/assets/[^"]+\.js)"',page)[1]
    assert API.encode() in get(WEB+asset)
    request=Request(API+"/query",data=json.dumps({"question":QUESTION}).encode(),
        headers={"Content-Type":"application/json","Origin":WEB})
    with LOCAL.open(request,timeout=110) as res:
        r=json.loads(res.read())
        token=res.headers['X-AskData-Session']
        assert res.headers['Access-Control-Allow-Origin']==WEB and res.headers['X-Trace-Id']==r['trace_id']
    headers={"X-AskData-Session":token}
    with LOCAL.open(Request(API+"/session",headers=headers)) as res:
        assert json.loads(res.read())["history"][-1]["trace_id"]==r["trace_id"]
    with LOCAL.open(Request(API+"/session",method="DELETE",headers=headers)) as res:
        assert res.status==204
    try:
        LOCAL.open(Request(API+"/session",headers=headers))
        raise AssertionError("session still exists")
    except HTTPError as e:
        assert e.code==404
    import sqlite3
    from contextlib import closing
    db=ROOT/"data/chinook.db"
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as conn:
        expected=conn.execute("SELECT COUNT(*) FROM Invoice WHERE Total>(SELECT AVG(Total) FROM Invoice)").fetchone()[0]
    assert sha256(db.read_bytes()).hexdigest()==DB_SHA
    print(json.dumps(dict(model=MODEL,question=QUESTION,response=r,reference=expected,
        frontend=True,session_cleanup=True,db_unchanged=True,metrics=json.loads(get(API+"/metrics"))),ensure_ascii=False,indent=2))
    return r["success"] and r["rows"]==[[expected]] and not r["truncated"]

def main():
    if sys.argv[1:] not in ([],["--smoke"]) or not __debug__:
        raise SystemExit("Usage: python -B start_local.py [--smoke]")
    os.chdir(ROOT)
    if any(not find_spec(n) for n in ("fastapi","uvicorn","onnxruntime","sqlglot","langchain_openai","rank_bm25")):
        raise SystemExit("Install requirements-win-py310.lock first. See README.md")
    if sha256(Path("data/chinook.db").read_bytes()).hexdigest()!=DB_SHA:
        raise SystemExit("Restore the original data/chinook.db from the archive.")
    if not Path("frontend/dist/index.html").is_file():
        raise SystemExit("Missing frontend/dist. See README.md to build.")
    from evaluation.download_models import SHA256
    for part,files in SHA256.items():
        for file,want in files.items():
            path=Path(".models")/part/file
            if not path.is_file() or sha256(path.read_bytes()).hexdigest()!=want:
                raise SystemExit("Missing or invalid ONNX asset: "+str(path))
    if any(port_busy(p) for p in (8001,5173)):
        raise SystemExit("Port 8001 or 5173 is in use. Stop the conflicting service first.")
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(("ASKDATA_","LANGSMITH_","LANGCHAIN_","OPENAI_","DASHSCOPE_","DEEPSEEK_"))}
    # Respect explicit column permissions and stricter resource settings.
    for name in ("ASKDATA_SQL_ALLOWLIST","ASKDATA_SQL_MAX_ROWS","ASKDATA_SQL_MAX_BYTES",
                 "ASKDATA_SQL_TIMEOUT_SECONDS","ASKDATA_MAX_CALLS","ASKDATA_MAX_TOKENS",
                 "ASKDATA_TIMEOUT_S","ASKDATA_MAX_INFLIGHT"):
        if name in os.environ:
            env[name]=os.environ[name]
    env.setdefault("ASKDATA_PLANNER_TIMEOUT_S",os.environ.get("ASKDATA_PLANNER_TIMEOUT_S","55"))
    env.update(PYTHONUTF8="1",ASKDATA_OFFLINE="1",ASKDATA_RETRIEVER="onnx",
        ASKDATA_LOCAL_MODEL=MODEL,ASKDATA_LOCAL_PORT="11436",ASKDATA_TABLE_ANSWER="1",
        ASKDATA_RESULT_CHECKS="1",OLLAMA_HOST="127.0.0.1:11436",OLLAMA_NO_CLOUD="1",
        OLLAMA_NUM_PARALLEL="1",OLLAMA_CONTEXT_LENGTH="4096")
    children=[]
    def launch(*args):
        child=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if "--smoke" in sys.argv else None,
            stderr=subprocess.DEVNULL if "--smoke" in sys.argv else None)
        children.append(child)
        return child
    close_job=None
    try:
        if not port_busy(11436):
            exe=shutil.which("ollama")
            if not exe:
                raise SystemExit("Ollama not on PATH. See README.md.")
            ollama=launch(exe,"serve")
            if os.name=="nt":
                close_job=contain_server(ollama)
            wait_url(ollama,OLLAMA+"/api/tags")
        models=json.loads(get(OLLAMA+"/api/tags"))["models"]
        if not any(m["name"]==MODEL and not m.get("remote_host") and not m.get("remote_model") for m in models):
            raise SystemExit("Local llama3:8b missing. Check OLLAMA_MODELS or use ollama pull llama3:8b.")
        print("Loading local model before accepting questions...",file=sys.stderr,flush=True)
        preload=Request(OLLAMA+"/api/generate",data=json.dumps({"model":MODEL,"stream":False}).encode(),
                        headers={"Content-Type":"application/json"})
        ready=json.loads(get(preload,timeout=150))
        if not ready.get("done") or ready.get("error"):
            raise SystemExit("Ollama failed to load the local model.")
        api=launch(sys.executable,"-B","-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","8001")
        wait_url(api,API+"/health")
        web=launch(sys.executable,"-B","-m","http.server","5173","--bind","127.0.0.1","--directory","frontend/dist")
        wait_url(web,WEB)
        if "--smoke" in sys.argv:
            return 0 if smoke() else 1
        print(WEB,"  Press Ctrl+C here to stop.",flush=True)
        webbrowser.open(WEB)
        while all(c.poll() is None for c in children):
            time.sleep(1)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if close_job is not None:
            close_job()
        for proc in reversed(children):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

if __name__=="__main__":
    raise SystemExit(main())
