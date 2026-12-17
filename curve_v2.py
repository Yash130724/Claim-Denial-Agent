"""Learning curve, second run: after the cold start rule was added to agent.review_claim.

The first curve (data/curve.json) showed that memory switched on but nearly empty scored below memory
switched off. The cold start rule was added because of that. This script reruns only the points the
rule can affect: for each of the curve banks it first recalls (no LLM call) for the 15 held-out claims,
and a bank is rerun only if fewer than agent.COLD_START_BELOW past claims come back for at least one
of them. Every other point, the 60-claim point and the no-memory reference are copied from
data/curve.json. Same 15 claims, same scoring rule (eval_v2.brief), no prompt changes, nothing seeded.

Reviews already scored are kept in data/curve_v2_partial.json until the run completes.

Run:  python curve_v2.py
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import agent
import curve
import eval_v2

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "curve_v2.json"
PARTIAL = ROOT / "data" / "curve_v2_partial.json"


def recalled_counts(bank_id, held_out):
    with agent._hindsight() as client:
        return [len(agent.recall_for_review(client, claim, bank_id)[1]) for claim in held_out]


def score_bank(bank_id, held_out, partial, lock):
    rows = partial.setdefault(bank_id, {})
    for claim in held_out:
        if claim["claim_id"] in rows:
            continue
        try:
            result = agent.review_claim(claim, use_memory=True, save=False, bank_id=bank_id)
        except Exception as exc:
            curve.say(f"  {bank_id} {claim['claim_id']} FAILED: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        row = {"claim_id": claim["claim_id"], "expected_risk": claim["expected_risk"],
               "expected_reason": claim["expected_reason"], "past_claims_recalled": len(result["past_claims"]),
               "cold_start": result["cold_start"], **eval_v2.brief(result, claim)}
        with lock:
            rows[claim["claim_id"]] = row
            PARTIAL.write_text(json.dumps(partial, ensure_ascii=False, indent=1), encoding="utf-8")
        curve.say(f"  {bank_id} {claim['claim_id']} recalled {row['past_claims_recalled']} "
                  f"{'cold' if row['cold_start'] else '    '} expected {claim['expected_risk']:6} got {row['risk_level']:6} "
                  f"risk {'ok  ' if row['risk_correct'] else 'MISS'} reason {'ok' if row['reason_correct'] else 'MISS'}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    first = json.loads(curve.OUT.read_text(encoding="utf-8"))
    reference = json.loads((ROOT / "data" / "eval_v2.json").read_text(encoding="utf-8"))
    held_out = [r["claim"] for r in reference["results"]]
    partial = json.loads(PARTIAL.read_text(encoding="utf-8")) if PARTIAL.exists() else {}

    banks = [curve.bank_for(size) for size in curve.SIZES]
    with ThreadPoolExecutor(max_workers=len(banks)) as pool:
        counts = dict(zip(banks, pool.map(lambda b: recalled_counts(b, held_out), banks)))
    rerun = [b for b in banks if min(counts[b]) < agent.COLD_START_BELOW]
    for b in banks:
        print(f"{b}: past claims recalled per claim {counts[b]} -> {'rerun' if b in rerun else 'kept from the first curve'}")

    lock, summary_lock, summary = threading.Lock(), threading.Lock(), agent.insurer_summary

    def locked_summary(*args, **kwargs):
        with summary_lock:
            return summary(*args, **kwargs)
    agent.insurer_summary = locked_summary
    with ThreadPoolExecutor(max_workers=max(1, len(rerun))) as pool:
        list(pool.map(lambda b: score_bank(b, held_out, partial, lock), rerun))
    missing = [f"{b}/{c['claim_id']}" for b in rerun for c in held_out if c["claim_id"] not in partial.get(b, {})]
    if missing:
        sys.exit(f"{len(missing)} reviews did not finish ({', '.join(missing[:6])}). Run again to retry them.")

    points = []
    for point in first["points"]:
        bank = point["bank"]
        if bank not in rerun:
            points.append({**point, "rerun": False,
                           "source": point["source"] if bank == curve.FULL_BANK else "data/curve.json (not run again)"})
            continue
        rows = [partial[bank][c["claim_id"]] for c in held_out]
        answered = {}
        for r in rows:
            answered[r["model"] or "none (formatting failed)"] = answered.get(r["model"] or "none (formatting failed)", 0) + 1
        points.append({"claims_in_memory": point["claims_in_memory"], "bank": bank, "source": "curve_v2.py",
                       "rerun": True, "cold_start_claims": sum(r["cold_start"] for r in rows),
                       "claims_seeded": point["claims_seeded"], **curve.summarise(rows),
                       "answered_by": answered, "results": rows})

    report = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": agent.CLAUDE_MODEL,
        "claims": len(held_out),
        "note": ("Second curve, after the cold start rule. Only the points where the rule fires for at least one "
                 "claim were run again; the others, the 60-claim point and the no-memory reference are unchanged."),
        "cold_start_below": agent.COLD_START_BELOW,
        "rerun_banks": rerun,
        "past_claims_recalled": counts,
        "no_memory": first["no_memory"],
        "points": points,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    PARTIAL.unlink(missing_ok=True)
    print(f"\nClaims in memory   risk level   risk and reason   (of {len(held_out)})")
    for p in points:
        print(f"{p['claims_in_memory']:>16}   {p['score']['risk']:>10}   {p['score']['risk_and_reason']:>15}   {'rerun' if p['rerun'] else ''}")
    print(f"{'no memory':>16}   {report['no_memory']['risk']:>10}   {report['no_memory']['risk_and_reason']:>15}")


if __name__ == "__main__":
    main()
