"""Run-to-run variation on the eval_v2 claims: three more runs of each mode.

The same 15 held-out claims (CLM-4001 to CLM-4015, read back from data/eval_v2.json, not regenerated),
the same scoring rule (eval_v2.brief), no prompt changes. Memory off is run three more times, and memory
on (the 60-claim "city-hospital" bank) three more times. Together with the original run in
data/eval_v2.json that makes four runs per mode. Predictions are not saved and nothing is retained.

Each memory-on run starts by rebuilding the four cached insurer summaries, as a fresh start would, so
the runs do not share one summary.

Every run is saved in data/eval_v2_repeats.json, with the mean and range per mode and the claims whose
result changed between runs. Reviews already done are kept in data/eval_v2_repeats_partial.json until
the script completes, so it can be run again after a failure.

Run:  python eval_v2_repeats.py
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import agent
import eval_v2

ROOT = Path(__file__).parent
SOURCE = ROOT / "data" / "eval_v2.json"
OUT = ROOT / "data" / "eval_v2_repeats.json"
PARTIAL = ROOT / "data" / "eval_v2_repeats_partial.json"
NEW_RUNS = 3
MODES = ("memory_on", "memory_off")
RULES = (("risk", "risk_correct"), ("risk_and_reason", "both_correct"))
lock = threading.Lock()


def say(text):
    with lock:
        print(text, flush=True)


def review(mode, run, claim, partial):
    key = f"{mode}/{run}"
    if claim["claim_id"] in partial.get(key, {}):
        return
    try:
        result = agent.review_claim(claim, use_memory=mode == "memory_on", save=False)
    except Exception as exc:
        say(f"  {key} {claim['claim_id']} FAILED: {type(exc).__name__}: {str(exc)[:160]}")
        return
    row = {"claim_id": claim["claim_id"], **eval_v2.brief(result, claim),
           "past_claims_recalled": len(result["past_claims"]), "cold_start": bool(result.get("cold_start"))}
    with lock:
        partial.setdefault(key, {})[claim["claim_id"]] = row
        PARTIAL.write_text(json.dumps(partial, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"  {key} {claim['claim_id']} expected {claim['expected_risk']:6} got {row['risk_level']:6} "
        f"risk {'ok  ' if row['risk_correct'] else 'MISS'} reason {'ok' if row['reason_correct'] else 'MISS'}")


def run_off(run, claims, partial):
    for claim in claims:
        review("memory_off", run, claim, partial)


def run_on(claims, partial):
    for run in range(1, NEW_RUNS + 1):
        if len(partial.get(f"memory_on/{run}", {})) < len(claims):
            for insurer in sorted({c["insurer"] for c in claims}):
                agent.insurer_summary(insurer, refresh=True)
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(lambda claim: review("memory_on", run, claim, partial), claims))


def summarise(runs, claims):
    out = {}
    for mode in MODES:
        mine = [r for r in runs if r["mode"] == mode]
        block = {"runs": len(mine)}
        for rule, _ in RULES:
            scores = [r["score"][rule] for r in mine]
            block[rule] = {"scores": scores, "mean": round(sum(scores) / len(scores), 2),
                           "min": min(scores), "max": max(scores)}
        changed = []
        for claim in claims:
            rows = [next(x for x in r["results"] if x["claim_id"] == claim["claim_id"]) for r in mine]
            if len({(x["risk_level"], x["risk_correct"], x["reason_correct"]) for x in rows}) > 1:
                changed.append({"claim_id": claim["claim_id"], "expected_risk": claim["expected_risk"],
                                "expected_reason": claim["expected_reason"],
                                "risk_level": [x["risk_level"] for x in rows],
                                "primary_category": [x["primary_category"] for x in rows],
                                "risk_correct": [x["risk_correct"] for x in rows],
                                "both_correct": [x["both_correct"] for x in rows]})
        block["claims_that_changed"] = changed
        out[mode] = block
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    claims = [r["claim"] for r in source["results"]]
    partial = json.loads(PARTIAL.read_text(encoding="utf-8")) if PARTIAL.exists() else {}

    with ThreadPoolExecutor(max_workers=NEW_RUNS + 1) as pool:
        jobs = [pool.submit(run_off, run, claims, partial) for run in range(1, NEW_RUNS + 1)]
        jobs.append(pool.submit(run_on, claims, partial))
        for job in jobs:
            job.result()
    missing = [f"{mode}/{run}/{c['claim_id']}" for mode in MODES for run in range(1, NEW_RUNS + 1) for c in claims
               if c["claim_id"] not in partial.get(f"{mode}/{run}", {})]
    if missing:
        sys.exit(f"{len(missing)} reviews did not finish ({', '.join(missing[:6])}). Run again to retry them.")

    runs = []
    for mode in MODES:
        first = [{"claim_id": r["claim"]["claim_id"], **r[mode]} for r in source["results"]]
        sets = [("original run, data/eval_v2.json", source["run_at"], first)]
        sets += [(f"repeat {run}", None, [partial[f"{mode}/{run}"][c["claim_id"]] for c in claims])
                 for run in range(1, NEW_RUNS + 1)]
        for n, (label, run_at, rows) in enumerate(sets):
            models = sorted({r["model"] or "none (formatting failed)" for r in rows})
            runs.append({"mode": mode, "run": n, "label": label, "run_at": run_at, "answered_by": models,
                         "score": {rule: sum(r[field] for r in rows) for rule, field in RULES},
                         "results": rows})

    report = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": agent.CLAUDE_MODEL,
        "claims": len(claims),
        "note": ("Run 0 of each mode is the original run in data/eval_v2.json; runs 1 to 3 are the repeats. "
                 "The original run predates the cold start rule; 'cold_start' on a repeat review says whether it fired."),
        "summary": summarise(runs, claims),
        "runs": runs,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    PARTIAL.unlink(missing_ok=True)
    for mode in MODES:
        for rule, _ in RULES:
            s = report["summary"][mode][rule]
            print(f"{mode:10} {rule:16} runs {s['scores']}  mean {s['mean']}  range {s['min']} to {s['max']}")
        print(f"{mode:10} changed: {[c['claim_id'] for c in report['summary'][mode]['claims_that_changed']]}")


if __name__ == "__main__":
    main()
