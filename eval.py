"""Held-out evaluation: 15 new claims the agent has never seen, memory on vs off.

The claims are built by the existing generator (data/generate.py), with IDs
from CLM-3001, and are NOT seeded into Hindsight. Results go to data/eval.json.

Run:  python eval.py
      python eval.py --claims-from data/eval.json --out data/eval_claude.json
          (reuse the exact claims of an earlier run instead of building them again)
"""

import argparse
import json
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "data"))

import generate  # noqa: E402  (data/generate.py)
from agent import CLAUDE_MODEL, review_claim  # noqa: E402
from test_agent import EXPECTED_RISK  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

SEED = 3001
OUT = ROOT / "data" / "eval.json"


def build_eval_claims():
    """3 claims per pattern plus 3 clean ones, with names not used by any existing claim."""
    rng = random.Random(SEED)
    used = set()
    for name in ("claims.json", "demo_claims.json"):
        used |= {c["patient_name"] for c in json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))}
    names = [n for n in generate.make_names(rng, 400) if n[0] not in used]

    plan = [(key, key) for key in generate.INSURERS for _ in range(3)]
    plan += [("room_rent", "clean"), ("cardiac_docs", "clean"), ("ped_waiting", "clean")]
    rng.shuffle(plan)

    claims = []
    for n, (insurer_key, scenario) in enumerate(plan):
        claim = generate.build_claim(
            rng, names, f"CLM-{3001 + n}", insurer_key, scenario, generate.CLAIM_TYPES[n % 2],
            date(2026, 12, 1) + timedelta(days=rng.randint(0, 14)),
        )
        claim["expected_pattern"] = scenario
        claims.append(claim)
    claims = generate.strip_internal(claims)

    failures = generate.validate_all([], claims)
    if failures:
        sys.exit("Generated eval claims failed validation:\n  " + "\n  ".join(failures))
    return claims


def brief(result, expected):
    return {
        "risk_level": result["risk_level"],
        "correct": result["risk_level"] == expected,
        "likely_reasons": result["likely_reasons"],
        "dropped_reasons": result.get("dropped_reasons", []),
        "fixes": result["fixes"],
        "missing_items": result["missing_items"],
        "cited_claims": result["cited_claims"],
        "formatting_failed": result.get("formatting_failed", False),
        "model": result.get("model"),
        "seconds": result["timings"]["total_s"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims-from", help="an earlier eval result file; its claims are reused unchanged")
    parser.add_argument("--out", default=str(OUT), help="where to write the result")
    args = parser.parse_args()
    out_path = Path(args.out).resolve()

    if args.claims_from:
        earlier = json.loads(Path(args.claims_from).read_text(encoding="utf-8"))
        claims = [row["claim"] for row in earlier["results"]]
        print(f"Reusing the {len(claims)} held-out claims in {args.claims_from}; none are in Hindsight.\n")
    else:
        claims = build_eval_claims()
        print(f"Built {len(claims)} held-out claims (CLM-3001 to CLM-{3000 + len(claims)}); none are in Hindsight.\n")
    rows = []
    for claim in claims:
        expected = EXPECTED_RISK[claim["expected_pattern"]]
        on = brief(review_claim(claim, use_memory=True, status=lambda m: print(f"    {m}"), save=False), expected)
        off = brief(review_claim(claim, use_memory=False, save=False), expected)
        rows.append({"claim": claim, "expected_pattern": claim["expected_pattern"], "expected_risk": expected,
                     "memory_on": on, "memory_off": off})
        print(f"{claim['claim_id']}  {claim['expected_pattern']:13} expected {expected:7} "
              f"ON {on['risk_level']:7}{'ok ' if on['correct'] else 'MISS'}  "
              f"OFF {off['risk_level']:7}{'ok ' if off['correct'] else 'MISS'}  "
              f"({on['seconds']}s / {off['seconds']}s)")

    def score(mode):
        return sum(r[mode]["correct"] for r in rows)

    by_pattern = {}
    for r in rows:
        p = by_pattern.setdefault(r["expected_pattern"], {"claims": 0, "memory_on": 0, "memory_off": 0})
        p["claims"] += 1
        p["memory_on"] += r["memory_on"]["correct"]
        p["memory_off"] += r["memory_off"]["correct"]

    answered_by = {}
    for r in rows:
        for mode in ("memory_on", "memory_off"):
            name = r[mode]["model"] or "none (formatting failed)"
            answered_by[name] = answered_by.get(name, 0) + 1

    report = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": CLAUDE_MODEL,
        "answered_by": answered_by,  # how many of the reviews each model actually wrote
        "claims_from": args.claims_from,
        "claims": len(rows),
        "score": {"memory_on": score("memory_on"), "memory_off": score("memory_off")},
        "by_pattern": by_pattern,
        "mean_seconds": {m: round(sum(r[m]["seconds"] for r in rows) / len(rows), 1)
                         for m in ("memory_on", "memory_off")},
        "expected_risk_by_pattern": EXPECTED_RISK,
        "results": rows,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nMemory ON : {report['score']['memory_on']} of {len(rows)} correct")
    print(f"Memory OFF: {report['score']['memory_off']} of {len(rows)} correct")
    for pattern, p in sorted(by_pattern.items()):
        print(f"  {pattern:13} ON {p['memory_on']}/{p['claims']}   OFF {p['memory_off']}/{p['claims']}")
    print(f"Answered by: {answered_by}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
