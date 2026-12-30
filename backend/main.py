"""HTTP boundary. Model dependencies load only after a query is admitted."""
import os
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from backend.service import QueryRequest, QueryResponse, QueryService, failure, public_response


SESSION = "X-AskData-Session"


def run_with_validation(question, *, verbose=False):
    from backend.validation.full_repair import run_with_validation as pipeline
    return pipeline(question, verbose=verbose)


def reply(answer, status_code=200, extra=None):
    headers = {"X-Trace-Id": answer.trace_id, "Cache-Control": "no-store", **(extra or {})}
    return JSONResponse(answer.model_dump(), status_code=status_code, headers=headers)


def create_app(*, runner=None, service=None):
    app = FastAPI(title="AskData", description="Natural language to SQL query agent")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", SESSION],
        expose_headers=[SESSION, "X-Trace-Id", "Retry-After"],
    )
    state = service or QueryService(limit=int(os.getenv("ASKDATA_MAX_INFLIGHT", "4")))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # FastAPI's default validation detail can echo the entire prompt.
        return reply(failure(uuid4().hex, "invalid_request"), 422)

    @app.post("/query", response_model=QueryResponse)
    async def query(req: QueryRequest, request: Request):
        trace_id = uuid4().hex
        started = state.try_enter()
        if started is None:
            return reply(failure(trace_id, "busy"), 429, {"Retry-After": "1"})
        answer = failure(trace_id, "internal_error")
        try:
            out = await run_in_threadpool(runner or run_with_validation, req.question, verbose=False)
            safe = public_response(out, trace_id)
            response = reply(safe)
            answer = safe
        except Exception:
            # Upstream exception text can contain credentials or database details.
            response = reply(answer, 500)
        finally:
            token = state.finish(request.headers.get(SESSION), answer, started)
        response.headers[SESSION] = token
        return response

    @app.get("/session")
    async def history(request: Request):
        entries = state.history(request.headers.get(SESSION))
        if entries is None:
            return reply(failure(uuid4().hex, "session_missing"), 404)
        return JSONResponse({"history": entries, "ttl_seconds": state.ttl}, headers={"Cache-Control": "no-store"})

    @app.delete("/session")
    async def clear(request: Request):
        state.history(request.headers.get(SESSION), clear=True)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.get("/metrics")
    async def metrics():
        return state.metrics()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


app = create_app()
