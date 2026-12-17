"""Learning curve: how the held-out score changes with the number of claims in memory.

The 60 seeded claims in data/claims.json are sorted by admission date. Four extra Hindsight banks are
created with the same mission as "city-hospital":

  curve-00  empty
  curve-10  the earliest 10 claims
  curve-20  the earliest 20 claims
  curve-40  the earliest 40 claims

The 15 held-out claims of eval_v2.py (CLM-4001 to CLM-4015, read back from data/eval_v2.json, not
regenerated) are reviewed against each bank with memory on, and scored with the same rule as eval_v2.py.
The 60-claim point and the no-memory reference are the existing results in data/eval_v2.json; they are
not run again. No prompt is changed. Predictions are not saved.

Safe to re-run: claims already retained in a bank are skipped, and reviews already scored are kept in
data/curve_partial.json until the run completes.

Run:  python curve.py            seed the banks, then score
      python curve.py --seed     seed only
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "data"))

import agent  # noqa: E402
import eval_v2  # noqa: E402  (the scoring rule: eval_v2.brief)
import seed  # noqa: E402  (data/seed.py: the mission and the narrative each claim is retained as)

sys.stdout.reconfigure(encoding="utf-8")

SIZES = [0, 10, 20, 40]
FULL_BANK, FULL_SIZE = agent.BANK_ID, 60
OUT = ROOT / "data" / "curve.json"
PARTIAL = ROOT / "data" / "curve_partial.json"
MODES = ("risk", "risk_and_reason")
print_lock = threading.Lock()


def bank_for(size):
    return f"curve-{size:02d}"


def say(text):
    with print_lock:
        print(text, flush=True)


def ensure_bank(client, bank_id, size):
    try:
        client.get_bank_config(bank_id)
    except Exception as exc:
        if getattr(exc, "status", None) != 404:
            raise
        client.create_bank(bank_id=bank_id, name=f"City Hospital (first {size} claims)",
                           mission=seed.MISSION, retain_mission=seed.MISSION)
        say(f"Bank '{bank_id}' created.")


def retained_ids(client, bank_id):
    ids, offset = set(), 0
    while True:
        page = client.list_documents(bank_id, limit=100, offset=offset)
        ids.update(d.id for d in page.items)
        offset += len(page.items)
        if not page.items or offset >= page.total:
            return ids


def retain_one(job):
    bank_id, c = job
    try:
        with agent._hindsight() as client:
            client.retain(
                bank_id=bank_id, content=seed.narrative(c), context="past insurance claim record",
                document_id=c["claim_id"], timestamp=f"{c['admission_date']}T10:00:00+05:30",
                tags=[c["insurer"]],
                metadata={"claim_id": c["claim_id"], "outcome": c["outcome"], "procedure": c["procedure"]},
            )
        say(f"  retained {c['claim_id']} in {bank_id}")
        return None
    except Exception as exc:
        say(f"  FAILED {c['claim_id']} in {bank_id}: {type(exc).__name__}: {str(exc)[:160]}")
        return f"{bank_id}/{c['claim_id']}"


def seed_banks():
    claims = sorted(json.loads((ROOT / "data" / "claims.json").read_text(encoding="utf-8")),
                    key=lambda c: (c["admission_date"], c["claim_id"]))
    jobs = []
    with agent._hindsight() as client:
        for size in SIZES:
            bank_id = bank_for(size)
            ensure_bank(client, bank_id, size)
            done = retained_ids(client, bank_id)
            extra = done - {c["claim_id"] for c in claims[:size]}
            if extra:
                sys.exit(f"{bank_id} holds documents it should not: {sorted(extra)[:5]}")
            todo = [c for c in claims[:size] if c["claim_id"] not in done]
            say(f"{bank_id}: {len(done)} of {size} already retained, {len(todo)} to retain.")
            jobs += [(bank_id, c) for c in todo]
    if jobs:
        with ThreadPoolExecutor(max_workers=4) as pool:
            failed = [f for f in pool.map(retain_one, jobs) if f]
        if failed:
            sys.exit(f"{len(failed)} retains failed: {', '.join(failed)}. Run again to retry them.")
    with agent._hindsight() as client:
        for size in SIZES:
            total = client.list_documents(bank_for(size), limit=1).total
            say(f"{bank_for(size)} now holds {total} documents (expected {size}).")
            if total != size:
                sys.exit("A bank does not hold the expected number of claims.")
    return {size: [c["claim_id"] for c in claims[:size]] for size in SIZES}


def summarise(rows):
    """Both scores and the per-category breakdown, from a list of scored reviews."""
    by_category = {}
    for r in rows:
        p = by_category.setdefault(r["expected_reason"].split(":")[0], {"claims": 0, "risk": 0, "risk_and_reason": 0})
        p["claims"] += 1
        p["risk"] += r["risk_correct"]
        p["risk_and_reason"] += r["both_correct"]
    return {"score": {"risk": sum(r["risk_correct"] for r in rows),
                      "risk_and_reason": sum(r["both_correct"] for r in rows)},
            "by_category": by_category,
            "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1)}


def score_bank(size, held_out, partial, lock):
    bank_id = bank_for(size)
    rows = partial.setdefault(bank_id, {})
    for claim in held_out:
        if claim["claim_id"] in rows:
            continue
        try:
            result = agent.review_claim(claim, use_memory=True, save=False, bank_id=bank_id)
        except Exception as exc:
            say(f"  {bank_id} {claim['claim_id']} FAILED: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        row = {"claim_id": claim["claim_id"], "expected_risk": claim["expected_risk"],
               "expected_reason": claim["expected_reason"], "past_claims_recalled": len(result["past_claims"]),
               **eval_v2.brief(result, claim)}
        with lock:
            rows[claim["claim_id"]] = row
            PARTIAL.write_text(json.dumps(partial, ensure_ascii=False, indent=1), encoding="utf-8")
        say(f"  {bank_id} {claim['claim_id']} expected {claim['expected_risk']:6} got {row['risk_level']:6} "
            f"risk {'ok  ' if row['risk_correct'] else 'MISS'} reason {'ok' if row['reason_correct'] else 'MISS'}")


def main():
    seeded = seed_banks()
    if "--seed" in sys.argv:
        return
    reference = json.loads((ROOT / "data" / "eval_v2.json").read_text(encoding="utf-8"))
    held_out = [r["claim"] for r in reference["results"]]  # the same 15 claims, exactly as they were scored before
    partial = json.loads(PARTIAL.read_text(encoding="utf-8")) if PARTIAL.exists() else {}

    # one bank per thread; the insurer-summary cache is a shared file, so that call takes turns
    lock, summary_lock, summary = threading.Lock(), threading.Lock(), agent.insurer_summary

    def locked_summary(*args, **kwargs):
        with summary_lock:
            return summary(*args, **kwargs)
    agent.insurer_summary = locked_summary
    with ThreadPoolExecutor(max_workers=len(SIZES)) as pool:
        list(pool.map(lambda size: score_bank(size, held_out, partial, lock), SIZES))

    missing = [f"{bank_for(s)}/{c['claim_id']}" for s in SIZES for c in held_out
               if c["claim_id"] not in partial.get(bank_for(s), {})]
    if missing:
        sys.exit(f"{len(missing)} reviews did not finish ({', '.join(missing[:6])}). Run again to retry them.")

    points = []
    for size in SIZES:
        rows = [partial[bank_for(size)][c["claim_id"]] for c in held_out]
        answered = {}
        for r in rows:
            answered[r["model"] or "none (formatting failed)"] = answered.get(r["model"] or "none (formatting failed)", 0) + 1
        points.append({"claims_in_memory": size, "bank": bank_for(size), "source": "curve.py",
                       "claims_seeded": seeded[size], **summarise(rows), "answered_by": answered, "results": rows})
    full_rows = [{"claim_id": r["claim"]["claim_id"], "expected_risk": r["expected_risk"],
                  "expected_reason": r["expected_reason"], **r["memory_on"]} for r in reference["results"]]
    points.append({"claims_in_memory": FULL_SIZE, "bank": FULL_BANK,
                   "source": f"data/eval_v2.json, run at {reference['run_at']} (not run again)",
                   **summarise(full_rows), "answered_by": reference["answered_by"], "results": full_rows})

    report = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": agent.CLAUDE_MODEL,
        "claims": len(held_out),
        "note": "One run per point. The 60-claim point and the no-memory reference come from data/eval_v2.json.",
        "no_memory": {mode: reference["score"][mode]["memory_off"] for mode in MODES},
        "points": points,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    PARTIAL.unlink(missing_ok=True)

    print(f"\nClaims in memory   risk level   risk and reason   (of {len(held_out)})")
    for p in points:
        print(f"{p['claims_in_memory']:>16}   {p['score']['risk']:>10}   {p['score']['risk_and_reason']:>15}")
    print(f"{'no memory':>16}   {report['no_memory']['risk']:>10}   {report['no_memory']['risk_and_reason']:>15}")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
