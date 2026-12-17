"""Held-out evaluation, second set: 15 new claims (CLM-4001 onwards), memory on vs off.

Each claim carries an expected risk level and an expected primary reason category. Two scores per mode:
  1. risk level correct
  2. risk level AND primary reason both correct

The claims are built by data/generate.py, are NOT seeded into Hindsight, and their expected values come
from how each claim was built, never from the reviews. No prompt was tuned on this set.

SCORING RULE (fixed before the first run; applied by code, the same way to both modes)

Expected values, by how the claim was built:
  room rent above the policy cap ............ risk high,   reason "room_rent"
  a required cardiac document left out ...... risk high,   reason "missing_document:<that document>"
  pre-existing disease inside waiting period  risk high,   reason "waiting_period"
  insurer that pays, but only after queries . risk medium, reason "insurer_query"
  nothing wrong ............................. risk low,    reason "none"

The review's PRIMARY reason is the first entry of likely_reasons. Its category is the first of these
patterns that matches its text (case ignored); if none match it is "other"; if the list is empty it is "none":
  room_rent ........ room rent | room category | room rate | room charge | proportionate
  waiting_period ... waiting period | pre-existing | PED
  insurer_query .... query | queries | queried | clarification | delay | slow | hold | asks for | requests
  missing_document . any document name agent.documents_named() recognises | missing | not attached

The reason is correct when:
  expected room_rent, waiting_period or insurer_query: the primary reason's category equals it.
  expected missing_document:<doc>: <doc> is recognised, by agent.documents_named(), in missing_items or
      in the primary reason. ("Holter and ECG report" counts if either the Holter or the ECG report is named.)
  expected none: likely_reasons is empty.

Run:  python eval_v2.py
"""

import json
import random
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "data"))

import generate  # noqa: E402  (data/generate.py)
# the scoring rule in the docstring above is implemented once, in agent.py, which also uses it for lessons
from agent import CLAUDE_MODEL, primary_category, reason_correct, review_claim  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

SEED = 4001
FIRST_ID = 4001
OUT = ROOT / "data" / "eval_v2.json"

EXPECTED = {  # scenario -> (risk level, reason category)
    "room_rent": ("high", "room_rent"),
    "cardiac_docs": ("high", "missing_document"),
    "ped_waiting": ("high", "waiting_period"),
    "slow_lenient": ("medium", "insurer_query"),
    "clean": ("low", "none"),
}
def build_claims():
    """3 claims per insurer pattern plus 3 clean ones, with names no existing claim uses."""
    rng = random.Random(SEED)
    used = set()
    for name in ("claims.json", "demo_claims.json"):
        used |= {c["patient_name"] for c in json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))}
    for name in ("eval.json", "eval_claude.json"):  # the first held-out set
        path = ROOT / "data" / name
        if path.exists():
            used |= {r["claim"]["patient_name"] for r in json.loads(path.read_text(encoding="utf-8"))["results"]}
    names = [n for n in generate.make_names(rng, 400) if n[0] not in used]

    plan = [(key, key) for key in generate.INSURERS for _ in range(3)]
    plan += [("room_rent", "clean"), ("cardiac_docs", "clean"), ("ped_waiting", "clean")]
    rng.shuffle(plan)

    claims = []
    for n, (insurer_key, scenario) in enumerate(plan):
        claim = generate.build_claim(
            rng, names, f"CLM-{FIRST_ID + n}", insurer_key, scenario, generate.CLAIM_TYPES[n % 2],
            date(2026, 12, 3) + timedelta(days=rng.randint(0, 12)),
        )
        risk, reason = EXPECTED[scenario]
        if reason == "missing_document":
            reason = f"missing_document:{claim['_missing_document']}"
        claim["expected_pattern"] = scenario
        claim["expected_risk"] = risk
        claim["expected_reason"] = reason
        claims.append(claim)
    claims = generate.strip_internal(claims)

    failures = generate.validate_all([], claims)
    if failures:
        sys.exit("Generated eval claims failed validation:\n  " + "\n  ".join(failures))
    return claims


def brief(result, claim):
    risk_ok = result["risk_level"] == claim["expected_risk"]
    reason_ok = reason_correct(result, claim["expected_reason"])
    return {
        "risk_level": result["risk_level"],
        "risk_raised_from": result.get("risk_raised_from"),
        "primary_category": primary_category(result),
        "risk_correct": risk_ok,
        "reason_correct": reason_ok,
        "both_correct": risk_ok and reason_ok,
        "likely_reasons": result["likely_reasons"],
        "dropped_reasons": result.get("dropped_reasons", []),
        "fixes": result["fixes"],
        "missing_items": result["missing_items"],
        "missing_documents": result.get("missing_documents", []),
        "cited_claims": result["cited_claims"],
        "formatting_failed": result.get("formatting_failed", False),
        "model": result.get("model"),
        "seconds": result["timings"]["total_s"],
    }


def main():
    claims = build_claims()
    print(f"Built {len(claims)} held-out claims (CLM-{FIRST_ID} to CLM-{FIRST_ID + len(claims) - 1}); "
          "none are in Hindsight.\n")
    rows = []
    for claim in claims:
        on = brief(review_claim(claim, use_memory=True, save=False), claim)
        off = brief(review_claim(claim, use_memory=False, save=False), claim)
        rows.append({"claim": claim, "expected_pattern": claim["expected_pattern"],
                     "expected_risk": claim["expected_risk"], "expected_reason": claim["expected_reason"],
                     "memory_on": on, "memory_off": off})

        def mark(r):
            return f"{r['risk_level']:7}{'ok  ' if r['risk_correct'] else 'MISS'} reason {'ok  ' if r['reason_correct'] else 'MISS'}"
        print(f"{claim['claim_id']}  expected {claim['expected_risk']:7}{claim['expected_reason'][:34]:35}"
              f"ON {mark(on)}  OFF {mark(off)}")

    def total(mode, key):
        return sum(r[mode][key] for r in rows)

    by_category = {}
    for r in rows:
        name = r["expected_reason"].split(":")[0]
        p = by_category.setdefault(name, {"claims": 0, "risk": {"memory_on": 0, "memory_off": 0},
                                          "risk_and_reason": {"memory_on": 0, "memory_off": 0}})
        p["claims"] += 1
        for mode in ("memory_on", "memory_off"):
            p["risk"][mode] += r[mode]["risk_correct"]
            p["risk_and_reason"][mode] += r[mode]["both_correct"]

    answered_by = {}
    for r in rows:
        for mode in ("memory_on", "memory_off"):
            name = r[mode]["model"] or "none (formatting failed)"
            answered_by[name] = answered_by.get(name, 0) + 1

    report = {
        "version": 2,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": CLAUDE_MODEL,
        "answered_by": answered_by,
        "claims": len(rows),
        "score": {"risk": {m: total(m, "risk_correct") for m in ("memory_on", "memory_off")},
                  "risk_and_reason": {m: total(m, "both_correct") for m in ("memory_on", "memory_off")}},
        "by_category": by_category,
        "risk_raised_by_document_check": sum(bool(r["memory_on"]["risk_raised_from"]) for r in rows),
        "mean_seconds": {m: round(sum(r[m]["seconds"] for r in rows) / len(rows), 1)
                         for m in ("memory_on", "memory_off")},
        "scoring_rule": __doc__.split("SCORING RULE", 1)[1].split("Run:", 1)[0].strip(),
        "results": rows,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    n = len(rows)
    print(f"\nRisk level correct          : memory ON {report['score']['risk']['memory_on']} of {n},"
          f" OFF {report['score']['risk']['memory_off']} of {n}")
    print(f"Risk level and reason correct: memory ON {report['score']['risk_and_reason']['memory_on']} of {n},"
          f" OFF {report['score']['risk_and_reason']['memory_off']} of {n}")
    print(f"Answered by: {answered_by}")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
