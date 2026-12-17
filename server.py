"""Claim Denial Agent: FastAPI server wrapping agent.py and serving the web frontend.

Run:  python server.py        then open http://localhost:8000

Open http://localhost:8000/?sample=1 to use the saved response in data/sample_review.json
instead of calling the agent (no Groq or Hindsight requests for reviews). Other sample modes:
?sample=failed (report could not be written) and ?sample=ratelimit (rate-limit notice).
"""

import copy
import json
import queue
import threading
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

import agent
import reset_demo
import worklist

ROOT = Path(__file__).parent
STATIC = ROOT / "static"
DATA = ROOT / "data"

app = FastAPI(title="Claim Denial Agent")


class ReviewRequest(BaseModel):
    claim: dict
    use_memory: bool = True
    sample: str | None = None  # "1", "failed" or "ratelimit": answer from data/sample_review.json


class OutcomeRequest(BaseModel):
    claim: dict
    outcome: str
    denial_reason: str = ""
    fix_applied: str = ""


class DraftRequest(BaseModel):
    claim: dict
    outcome: str
    insurer_reason: str = ""


class AppealResultRequest(BaseModel):
    claim: dict
    result: str  # succeeded, partly or failed
    approach: str = ""
    insurer_reason: str = ""


def _read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _error(exc, status=502):
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=status)


def _is_hindsight_timeout(exc):
    """True for a timed-out or dropped connection to Hindsight (not for Groq errors or bad requests)."""
    import aiohttp

    return isinstance(exc, (TimeoutError, aiohttp.ClientConnectionError))


def _with_retry(call, on_retry=None):
    """Run call(); if Hindsight times out, try once more. A second failure is raised to the caller."""
    try:
        return call()
    except Exception as exc:
        if not _is_hindsight_timeout(exc):
            raise
        if on_retry:
            on_retry("Memory did not respond in time. Trying once more")
        time.sleep(1)
        return call()


def _progress(message):
    """Turn an agent status line into an event the frontend can place on its three-step list."""
    if message.startswith("Recalling"):
        return {"step": 1, "message": message}
    if message.startswith("Reasoning"):
        return {"step": 2, "message": message}
    if message.startswith("Writing"):
        return {"step": 3, "message": message}
    return {"notice": message}  # rate limits, retries, formatting fallback


def _sample_review(request, status):
    """Replay the saved response with short pauses, so the UI can be built without spending requests."""
    saved = _read_json("sample_review.json")
    result = copy.deepcopy(saved["with_memory" if request.use_memory else "without_memory"])
    result["claim_id"], result["insurer"] = request.claim["claim_id"], request.claim["insurer"]
    if request.use_memory:
        status(f"Recalling past claims with {request.claim['insurer']}")
        time.sleep(0.7)
        status(f"Reasoning over {len(result['past_claims'])} past claims")
        time.sleep(1.4)
    status("Writing the report" if request.use_memory else "Writing the report (no memory used)")
    if request.sample == "ratelimit":
        time.sleep(0.6)
        status("Rate limited, retrying in 4s")
        time.sleep(4)
    time.sleep(0.8)
    if request.sample == "failed":
        status("Could not format the answer; showing the recalled claims instead")
        result.update({"formatting_failed": True, "risk_level": "medium", "likely_reasons": [], "fixes": [],
                       "missing_items": [], "dropped_reasons": [],
                       "cited_claims": [{"claim_id": c["claim_id"], "reason": c["facts"][0][:160],
                                         "outcome": c["outcome"]} for c in result["past_claims"]]})
    result["sample"] = True
    return result


def _run_review(request, status):
    if request.sample:
        return _sample_review(request, status or (lambda message: None))
    # Hindsight is called before the LLM in a review, so a retry here does not spend a second LLM request
    return _with_retry(lambda: agent.review_claim(request.claim, use_memory=request.use_memory, status=status),
                       on_retry=status)


# ---------------------------------------------------------------- API


@app.get("/api/claims")
def claims():
    """The demo claims, without the held-out test label, each with what the desk has logged for it (if anything)."""
    logged = agent.logged_outcomes()
    return [{**{k: v for k, v in c.items() if k != "expected_pattern"}, "logged": logged.get(c["claim_id"])}
            for c in _read_json("demo_claims.json")]


@app.get("/api/stats")
def stats():
    """Claim count in the bank and the held-out evaluation summary."""
    out = {"count": None, "eval": None}
    try:
        out["count"] = _with_retry(agent.claims_learned)
    except Exception as exc:
        out["count_error"] = f"{type(exc).__name__}: {exc}"
    out["model"] = agent.CLAUDE_MODEL
    # the second held-out set: risk level, and risk level plus primary reason (see eval_v2.py)
    if (DATA / "eval_v2.json").exists():
        report = _read_json("eval_v2.json")
        out["eval"] = {key: report[key] for key in ("claims", "score", "by_category", "model")}
        # mean and range over the repeat runs (see eval_v2_repeats.py), when they exist
        if (DATA / "eval_v2_repeats.json").exists():
            summary = _read_json("eval_v2_repeats.json")["summary"]
            out["eval"]["repeats"] = {mode: {key: block[key] for key in ("runs", "risk", "risk_and_reason")}
                                      for mode, block in summary.items()}
    # the learning curve: the same 15 claims scored against banks holding 0, 10, 20, 40 and 60 claims (see curve.py)
    # curve_v2.json is the curve after the cold start rule (curve_v2.py); curve.json is the first curve
    curve_file = next((name for name in ("curve_v2.json", "curve.json") if (DATA / name).exists()), None)
    if curve_file:
        curve = _read_json(curve_file)
        out["curve"] = {"claims": curve["claims"], "model": curve["model"], "no_memory": curve["no_memory"],
                        "points": [{key: p[key] for key in ("claims_in_memory", "score", "by_category")}
                                   for p in curve["points"]]}
        # the dashed no-memory lines use the mean of the repeat runs when they exist, not the single run
        repeats = out.get("eval", {}).get("repeats", {}).get("memory_off")
        if repeats:
            out["curve"]["no_memory_mean"] = {"runs": repeats["runs"], "risk": repeats["risk"]["mean"],
                                              "risk_and_reason": repeats["risk_and_reason"]["mean"]}
    return out


@app.get("/api/track-record")
def track_record():
    """Predictions made, outcomes logged, how many matched, and the last 3 lessons (from data/predictions.json)."""
    return agent.track_record()


@app.post("/api/review")
def review(request: ReviewRequest):
    """Review a claim and return the result in one response."""
    try:
        return _run_review(request, None)
    except Exception as exc:
        return _error(exc)


@app.post("/api/review/stream")
def review_stream(request: ReviewRequest):
    """Same review, streamed as one JSON object per line: progress events, then {"result": ...}."""
    events = queue.Queue()

    def work():
        try:
            events.put({"result": _run_review(request, lambda m: events.put(_progress(m)))})
        except Exception as exc:
            events.put({"error": f"{type(exc).__name__}: {exc}"})
        events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/insurer/{name}")
def insurer(name: str, refresh: bool = False):
    """Cached summary of what memory knows about an insurer, and its last 3 logged outcomes."""
    try:
        return {"insurer": name, "summary": _with_retry(lambda: agent.insurer_summary(name, refresh=refresh)),
                "recent": _with_retry(lambda: agent.recent_outcomes(name, limit=3))}
    except Exception as exc:
        return _error(exc)


@app.post("/api/outcome")
def outcome(request: OutcomeRequest):
    """Log an outcome; returns the new claim count and the refreshed insurer panel."""
    try:
        # safe to repeat: the claim ID is the document ID, so a second retain replaces the first
        saved = _with_retry(lambda: agent.log_outcome(request.claim, {"outcome": request.outcome,
                                                                      "denial_reason": request.denial_reason.strip(),
                                                                      "fix_applied": request.fix_applied.strip()}))
        return {"claim_id": request.claim["claim_id"], "count": _with_retry(agent.claims_learned),
                "summary": saved.get("insurer_summary"),
                "prediction": saved.get("prediction"), "track": agent.track_record(),
                "recent": _with_retry(lambda: agent.recent_outcomes(request.claim["insurer"], limit=3))}
    except Exception as exc:
        return _error(exc)


@app.post("/api/draft")
def draft(request: DraftRequest):
    """Draft an appeal or query reply for a claim, with a recommendation counted from past attempts in memory."""
    try:
        # Hindsight is called before the writer model, so a retry here does not spend a second draft
        return _with_retry(lambda: agent.draft_response(request.claim, request.outcome, request.insurer_reason.strip()))
    except Exception as exc:
        return _error(exc)


@app.post("/api/appeal-result")
def appeal_result(request: AppealResultRequest):
    """Log how an appeal or query reply ended and the approach used, so later drafts count it."""
    try:
        saved = _with_retry(lambda: agent.log_appeal_result(request.claim, request.result, request.approach.strip(),
                                                            request.insurer_reason.strip()))
        return {**saved, "logged": agent.logged_outcomes().get(request.claim["claim_id"])}
    except ValueError as exc:
        return _error(exc, status=400)
    except Exception as exc:
        return _error(exc)


@app.get("/api/worklist")
def worklist_get():
    """Today's worklist from the cache: {"summary", "rows"}. Runs no reviews."""
    try:
        return worklist.snapshot()
    except Exception as exc:
        return _error(exc)


@app.post("/api/worklist/run")
def worklist_run():
    """Review every pending claim not reviewed yet (memory on, a few at a time), streamed one JSON object per line:
    {"start"}, then {"progress"} or {"failed"} per claim, then {"result": the worklist}."""
    events = queue.Queue()

    def review(claim):
        # Hindsight is called before the LLM in a review, so a retry here does not spend a second LLM request
        return _with_retry(lambda: agent.review_claim(claim, use_memory=True, save=False))

    def work():
        try:
            events.put({"result": worklist.run(on_event=events.put, review=review)})
        except Exception as exc:
            events.put({"error": f"{type(exc).__name__}: {exc}"})
        events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/reset")
def reset():
    """Same as reset_demo.py: delete logged demo and worklist claims, lessons, appeal results and predictions,
    clear the summary cache and the worklist cache."""
    try:
        return {**_with_retry(reset_demo.reset), "track": agent.track_record()}
    except Exception as exc:
        return _error(exc)


# ---------------------------------------------------------------- frontend


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    import uvicorn

    print("Claim Denial Agent: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
