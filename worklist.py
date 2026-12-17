"""Today's worklist: every pending claim reviewed with memory on, sorted by risk.

The pending claims are data/worklist_claims.json (CLM-5001 to CLM-5012, built by data/generate_worklist.py;
not seeded, not part of any evaluation). Each review is cached in data/worklist_cache.json, so reopening
the page does not run it again. reset_demo.py clears the cache.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import agent

ROOT = Path(__file__).parent
CLAIMS_FILE = ROOT / "data" / "worklist_claims.json"
CACHE_FILE = ROOT / "data" / "worklist_cache.json"  # {claim ID: {"review": ..., "reviewed_at": ...}}
WORKERS = 3  # reviews run a few at a time
RISK_ORDER = {"high": 0, "medium": 1, "low": 2}  # anything else (not reviewed yet) sorts last
_lock = threading.Lock()  # guards the cache file and data/predictions.json
_running = threading.Lock()  # one run at a time


def pending_claims():
    """The pending claims, without the label that says how each was built."""
    claims = json.loads(CLAIMS_FILE.read_text(encoding="utf-8"))
    return [{k: v for k, v in c.items() if k != "expected_pattern"} for c in claims]


def claim_ids():
    return [c["claim_id"] for c in pending_claims()]


def load_cache():
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def clear_cache():
    """Forget every cached review. Returns how many there were."""
    with _lock:
        count = len(load_cache())
        CACHE_FILE.unlink(missing_ok=True)
    return count


def make_row(claim, entry=None):
    """One table row. entry is the cached {"review", "reviewed_at"} for the claim, if it has been reviewed."""
    review = (entry or {}).get("review")
    reasons = (review or {}).get("likely_reasons") or []
    return {
        "claim_id": claim["claim_id"], "patient_name": claim["patient_name"], "insurer": claim["insurer"],
        "procedure": claim["procedure"], "amount": claim["amount"],
        "risk_level": review["risk_level"] if review else None,
        "primary_reason": reasons[0]["reason"] if reasons else None,
        "missing_documents": list(review.get("missing_items") or []) if review else [],
        "reviewed_at": (entry or {}).get("reviewed_at"),
        "claim": claim, "review": review,
    }


def sort_rows(rows):
    """High risk first, then medium, low, and claims not reviewed yet. Larger amounts first within a level."""
    return sorted(rows, key=lambda r: (RISK_ORDER.get(r["risk_level"], len(RISK_ORDER)), -r["amount"], r["claim_id"]))


def summarise(rows):
    """The header figures. The rupee figure is the amount CLAIMED on high-risk claims, not money saved."""
    high = [r for r in rows if r["risk_level"] == "high"]
    amount = sum(r["amount"] for r in high)
    return {"pending": len(rows), "reviewed": sum(1 for r in rows if r["risk_level"]),
            "high_risk": len(high), "high_risk_amount": amount,
            "high_risk_amount_text": agent.rupees_indian(amount)}


def snapshot():
    """The worklist as the page shows it: {"summary", "rows"} from the claims file and the cache."""
    cache = load_cache()
    rows = sort_rows([make_row(c, cache.get(c["claim_id"])) for c in pending_claims()])
    return {"summary": summarise(rows), "rows": rows}


def _default_review(claim):
    return agent.review_claim(claim, use_memory=True, save=False)


def run(on_event=None, review=_default_review, workers=WORKERS):
    """Review every pending claim that is not cached yet, a few at a time. Returns snapshot().

    on_event receives {"start": {"total", "done"}}, then per claim {"progress": {"claim_id", "done", "total",
    "risk_level"}} or {"failed": {"claim_id", "error", "done", "total"}}. A review whose report could not
    be written is shown but not cached, so the next run tries it again.
    """
    emit = on_event or (lambda event: None)
    if not _running.acquire(blocking=False):
        raise RuntimeError("the worklist reviews are already running")
    try:
        claims = pending_claims()
        cache = load_cache()
        todo = [c for c in claims if c["claim_id"] not in cache]
        done = [len(claims) - len(todo)]
        emit({"start": {"total": len(claims), "done": done[0]}})

        def one(claim):
            try:
                result = review(claim)
            except Exception as exc:
                with _lock:
                    done[0] += 1
                    emit({"failed": {"claim_id": claim["claim_id"], "error": f"{type(exc).__name__}: {exc}",
                                     "done": done[0], "total": len(claims)}})
                return
            with _lock:
                done[0] += 1
                if result.get("formatting_failed"):
                    emit({"failed": {"claim_id": claim["claim_id"], "error": "the report could not be written",
                                     "done": done[0], "total": len(claims)}})
                    return
                agent.save_prediction(claim, result)  # the same record a single-claim review keeps
                cache[claim["claim_id"]] = {"review": result,
                                            "reviewed_at": datetime.now(agent.IST).isoformat(timespec="seconds")}
                CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                emit({"progress": {"claim_id": claim["claim_id"], "done": done[0], "total": len(claims),
                                   "risk_level": result["risk_level"]}})

        if todo:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one, todo))
        return snapshot()
    finally:
        _running.release()
