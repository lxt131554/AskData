"""Pinned OpenAI-compatible adapter. Real connection and ephemeral credential only after a new grant."""
from contextlib import contextmanager
import json
import time
import httpx
from langchain_core.messages import AIMessage
from backend.core.runtime import RunStopped
from v21.wallet import Stop

URL="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
MODEL="deepseek-v4-pro"
TARGET=("dashscope",MODEL)


def model_spec():
    return dict(provider="dashscope",endpoint=URL,model=MODEL,temperature=0,
                enable_thinking=False,stream=False,redirects=False,proxy=False)


def payload(text,limit):
    return dict(model=MODEL,temperature=0,enable_thinking=False,stream=False,
                messages=[dict(role="user",content=text)],max_tokens=limit)


class Adapter:
    target=TARGET

    def __init__(self,session,wallet,slot):
        self.session,self.wallet,self.slot=session,wallet,slot
        self.calls=[]
        self.failure=None

    def client(self,role,target,temp):
        if target!=TARGET or temp!=0 or role not in ("planner","coder","validator"):
            raise Stop("unexpected_role_or_target")
        adapter=self

        class Client:
            def invoke(self,prompt,config=None,**kw):
                body=kw["extra_body"]
                if (set(body)!={"max_tokens","enable_thinking"} or body["enable_thinking"] is not False
                        or kw["temperature"]!=0 or len(prompt.to_messages())!=1):
                    raise RunStopped("bad_model_settings")
                text=prompt.to_messages()[0].content
                try:
                    return adapter.dispatch(role,text,body["max_tokens"],kw["timeout"])
                except Stop as error:
                    adapter.failure=str(error)
                    raise RunStopped(str(error)) from None
        return Client()

    def dispatch(self,role,text,limit,timeout):
        outgoing=payload(text,limit)
        number,seconds=self.wallet.reserve(self.slot,role,text,limit,timeout)
        call=dict(number=number,role=role,status="pending",prompt_bytes=len(text.encode()),
                  prompt_sha=self.wallet.rows[-1]["prompt_sha"])
        self.calls.append(call)
        started=time.perf_counter()
        try:
            response=self.session.post(URL,json=outgoing,timeout=seconds)
            call["http"]=response.status_code
            response.raise_for_status()
            data=response.json()
            usage=data["usage"]
            i,o=usage["prompt_tokens"],usage["completion_tokens"]
            call.update(input=i,output=o)
            self.wallet.settle(number,i,o,request_id=data.get("id"),http=response.status_code)
            if data.get("model")!=MODEL or usage.get("total_tokens")!=i+o or (
                usage.get("completion_tokens_details") or {}).get("reasoning_tokens",0):
                self.wallet.append("fatal",number=number,reason="model_or_usage_drift")
                raise Stop("model_or_usage_drift")
            choice=data["choices"][0]
            content=choice["message"]["content"]
            call.update(finish=choice["finish_reason"],content=content)
            if (not isinstance(content,str) or not content.strip() or choice["finish_reason"]!="stop"
                    or choice["message"].get("reasoning_content")):
                raise Stop("unusable_reply")
            self.wallet.remaining()
            if time.perf_counter()-started>seconds:
                raise Stop("response_timeout")
            call.update(status="ok")
            return AIMessage(content=content,usage_metadata=dict(input_tokens=i,output_tokens=o,total_tokens=i+o))
        except (IndexError,KeyError,TypeError,ValueError):
            call["status"]="invalid_response"
            raise Stop("invalid_response") from None
        except Exception as exc:
            call["status"]=type(exc).__name__
            raise
        finally:
            call["ms"]=round(1000*(time.perf_counter()-started),3)
            self.wallet.append("attempt",slot=self.slot,**call)


@contextmanager
def live_session(stage,approval):
    import getpass
    import sys
    if not sys.stdin.isatty() or sys.stdin is not sys.__stdin__ or approval!="P21-"+stage+"-NEW-AUTHORIZATION":
        raise Stop("new_interactive_approval_required")
    # Never reuse environment credentials or any previous grant.
    if input("Confirm this stage's displayed caps, model, current prices and balance. Type "+stage+": ")!=stage:
        raise Stop("not_confirmed")
    key=getpass.getpass("Enter newly authorized DashScope key (hidden): ").strip()
    if not key:
        raise Stop("missing_key")
    with httpx.Client(headers={"Authorization":"Bearer "+key},trust_env=False,
                      follow_redirects=False,transport=httpx.HTTPTransport(retries=0,trust_env=False)) as session:
        session.p21_authorized=True
        yield session


def mock_session():
    def mock(request):
        assert str(request.url)==URL and "authorization" not in request.headers
        body=json.loads(request.content)
        text=body["messages"][0]["content"]
        assert body==payload(text,body["max_tokens"])
        if "structured plan" in text or "Plan one read-only" in text:
            db=text.split("Database: ",1)[1].splitlines()[0]
            table=text.split("Table: ",1)[1].splitlines()[0]
            col=text.split("  - ",1)[1].split()[0]
            content=json.dumps(dict(database=db,objects=[table+"."+col],instruction="probe",output="ping"))
        elif "QA judge" in text:
            content='{"verdict":"pass","reason":"synthetic"}'
        else:
            content="SELECT 1 AS ping"
        return httpx.Response(200,json=dict(model=MODEL,id="mock-request",usage=dict(
          prompt_tokens=100,completion_tokens=40,total_tokens=140),choices=[dict(finish_reason="stop",
          message=dict(content=content))]))
    return httpx.Client(transport=httpx.MockTransport(mock),trust_env=False)
