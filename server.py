"""
FastAPI + Server-Sent Events (SSE) production server for Zenith.
Replaces Streamlit for lightweight, free cloud deployment (Hugging Face Spaces, Render, Railway).
"""
import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.graph import run_zenith_pipeline
from src.nodes import llm_client, memory_client
from src.pdf_generator import generate_research_pdf

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Zenith — Autonomous Deep Research Engine",
    version="2.0.0",
    description="LangGraph cyclic autonomous deep research backend with SSE streaming and PDF export.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ZENITH_ALLOWED_ORIGINS", "").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ---- Abuse protection (free-tier API quota + CSRF) -------------------------
MAX_CONCURRENT_RUNS = int(os.getenv("ZENITH_MAX_CONCURRENT_RUNS", "2"))
RATE_LIMIT_RUNS_PER_HOUR = int(os.getenv("ZENITH_RUNS_PER_HOUR_PER_IP", "20"))
MAX_PDF_BODY_BYTES = 2_000_000
_run_slots = threading.BoundedSemaphore(MAX_CONCURRENT_RUNS)
_rate_lock = threading.Lock()
_rate_log: Dict[str, List[float]] = {}

CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; "
    "img-src 'self' data:; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    # CSRF defence: state-changing requests must come from the same origin
    if request.method == "POST":
        origin = request.headers.get("origin")
        host = request.headers.get("host", "")
        if origin and origin.split("://", 1)[-1] != host and origin not in os.getenv(
            "ZENITH_ALLOWED_ORIGINS", ""
        ):
            return JSONResponse({"error": "Cross-origin request blocked"}, status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def _rate_limited(ip: str) -> bool:
    now = time.time()
    with _rate_lock:
        hits = [t for t in _rate_log.get(ip, []) if now - t < 3600]
        if len(hits) >= RATE_LIMIT_RUNS_PER_HOUR:
            _rate_log[ip] = hits
            return True
        hits.append(now)
        _rate_log[ip] = hits
        return False

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _serialize_item(item: Any) -> Any:
    if hasattr(item, "model_dump"):
        return item.model_dump()
    if isinstance(item, list):
        return [_serialize_item(x) for x in item]
    if isinstance(item, dict):
        return {k: _serialize_item(v) for k, v in item.items()}
    return item


def _serialize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Convert ZenithState (including Pydantic objects) into JSON-safe dictionary."""
    return {
        "original_query": state.get("original_query", ""),
        "current_query": state.get("current_query", ""),
        "depth": state.get("depth", 0),
        "max_depth": state.get("max_depth", 2),
        "step_count": state.get("step_count", 0),
        "max_steps": state.get("max_steps", 50),
        "final_report": state.get("final_report", ""),
        "structured_brief": _serialize_item(state.get("structured_brief", {})),
        "verification": _serialize_item(state.get("verification", {})),
        "all_search_results": _serialize_item(state.get("all_search_results", [])),
        "structured_findings": _serialize_item(state.get("structured_findings", [])),
        "trajectory": _serialize_item(state.get("trajectory", [])),
        "backtrack_log": _serialize_item(state.get("backtrack_log", [])),
        "cache_stats": _serialize_item(state.get("cache_stats", {})),
        "visited_terms": _serialize_item(state.get("visited_terms", [])),
        "unknown_terms": _serialize_item(state.get("unknown_terms", [])),
    }


def _sse_format(event_name: str, data: Dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event_name}\ndata: {payload}\n\n"


@app.get("/")
async def index() -> FileResponse:
    """Serve the minimal Stitch-architected 3-pane workspace."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> JSONResponse:
    """Return service health, active LLM model, and semantic cache telemetry."""
    stats = memory_client.get_stats()
    return JSONResponse(
        {
            "status": "ok",
            "version": "2.0.0",
            "model": llm_client.model_name,
            "memory": {
                "total_entries": stats.get("total_entries", 0),
                "backend_type": stats.get("backend_type", ""),
                "session_hits": stats.get("session_hits", 0),
                "session_misses": stats.get("session_misses", 0),
            },
        }
    )


@app.get("/api/memory")
async def get_memory() -> JSONResponse:
    """Return full semantic vector store stats and persisted entries."""
    return JSONResponse(memory_client.get_stats())


@app.get("/api/memory/probe")
async def probe_memory(q: str = Query(..., min_length=1)) -> JSONResponse:
    """Run a live cosine-similarity probe against the persistent vector store."""
    matches = memory_client.retrieve_research(q, n_results=6, min_similarity=0.30)
    return JSONResponse({"query": q, "matches": _serialize_item(matches)})


@app.post("/api/memory/clear")
async def clear_memory() -> JSONResponse:
    """Clear all vectors from semantic cache."""
    memory_client.clear_all()
    return JSONResponse({"cleared": True, "stats": memory_client.get_stats()})


@app.post("/api/export/pdf")
async def export_pdf(request: Request) -> Response:
    """Generate and stream a downloadable PDF technical brief from state JSON."""
    raw = await request.body()
    if len(raw) > MAX_PDF_BODY_BYTES:
        return JSONResponse({"error": "Payload too large"}, status_code=413)
    try:
        payload = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Invalid payload"}, status_code=400)
    pdf_bytes = generate_research_pdf(payload)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="zenith_technical_brief.pdf"'
        },
    )


@app.get("/api/research/stream")
async def stream_research(
    request: Request,
    query: str = Query(..., min_length=2, max_length=500),
    max_depth: int = Query(2, ge=0, le=5),
    max_steps: int = Query(50, ge=10, le=60),
    search_mode: str = Query("advanced"),
    include_domains: str = Query(""),
    exclude_domains: str = Query(""),
    use_cache: bool = Query(True),
) -> StreamingResponse:
    """Stream real-time LangGraph execution steps and final cited brief via SSE."""
    client_ip = request.client.host if request.client else "unknown"
    if _rate_limited(client_ip):
        return JSONResponse(
            {"error": f"Rate limit reached ({RATE_LIMIT_RUNS_PER_HOUR} runs/hour). Try later."},
            status_code=429,
        )
    if not _run_slots.acquire(blocking=False):
        return JSONResponse(
            {"error": "Server busy: too many concurrent research runs. Retry shortly."},
            status_code=503,
        )
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    inc_list: List[str] = [d.strip() for d in include_domains.split(",") if d.strip()]
    exc_list: List[str] = [d.strip() for d in exclude_domains.split(",") if d.strip()]
    mode = search_mode if search_mode in ("basic", "advanced") else "advanced"

    def progress_cb(
        node_name: str,
        progress: float,
        status_msg: str,
        snapshot_state: Dict[str, Any],
    ) -> None:
        trajectory = snapshot_state.get("trajectory", [])
        last_step = trajectory[-1] if trajectory else {}
        event_payload = {
            "node": node_name,
            "progress": round(float(progress), 4),
            "status": status_msg,
            "step": _serialize_item(last_step),
            "depth": snapshot_state.get("depth", 0),
            "max_depth": snapshot_state.get("max_depth", max_depth),
            "step_count": snapshot_state.get("step_count", 0),
            "sources_count": len(snapshot_state.get("all_search_results", [])),
            "claims_count": len(snapshot_state.get("structured_findings", [])),
            "cache_hits": snapshot_state.get("cache_stats", {}).get("hits", 0),
            "visited_terms": _serialize_item(snapshot_state.get("visited_terms", [])),
            "unknown_terms": _serialize_item(snapshot_state.get("unknown_terms", [])),
        }
        loop.call_soon_threadsafe(queue.put_nowait, ("step", event_payload))

    def worker() -> None:
        try:
            res = run_zenith_pipeline(
                query=query.strip(),
                max_depth=max_depth,
                max_steps=max_steps,
                search_depth_mode=mode,
                include_domains=inc_list,
                exclude_domains=exc_list,
                use_cache=use_cache,
                progress_callback=progress_cb,
            )
            if res.get("success"):
                payload = _serialize_state(res.get("state", {}))
                payload["memory_stats"] = memory_client.get_stats()
                loop.call_soon_threadsafe(queue.put_nowait, ("complete", payload))
            else:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ("error", {"error": res.get("error", "Pipeline failed")}),
                )
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", {"error": str(exc)}))
        finally:
            _run_slots.release()
            loop.call_soon_threadsafe(queue.put_nowait, ("_end", {}))

    threading.Thread(target=worker, daemon=True).start()

    async def event_generator():
        while True:
            try:
                evt_name, evt_data = await asyncio.wait_for(queue.get(), timeout=10.0)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue

            if evt_name == "_end":
                break
            yield _sse_format(evt_name, evt_data)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
