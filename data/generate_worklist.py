"""Build the 12 pending claims of the daily worklist: data/worklist_claims.json (CLM-5001 to CLM-5012).

Uses the claim builder in generate.py, with its own random stream so no other data set changes.
Three claims per insurer. Six have a gap (two each: room rent above the cap, a cardiac document left
out, a pre-existing disease inside its waiting period); three have nothing wrong; three go to the
insurer that pays only after queries. The claims are not seeded into Hindsight and are not part of any
evaluation. No LLM is called.

Run:  python data/generate_worklist.py
"""

import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).parent
sys.path.insert(0, str(DATA_DIR))

import generate  # noqa: E402

SEED = 5001
FIRST_ID = 5001
OUT = DATA_DIR / "worklist_claims.json"
PLAN = [  # (insurer, scenario)
    ("room_rent", "room_rent"), ("room_rent", "room_rent"), ("room_rent", "clean"),
    ("cardiac_docs", "cardiac_docs"), ("cardiac_docs", "cardiac_docs"), ("cardiac_docs", "clean"),
    ("ped_waiting", "ped_waiting"), ("ped_waiting", "ped_waiting"), ("ped_waiting", "clean"),
    ("slow_lenient", "slow_lenient"), ("slow_lenient", "slow_lenient"), ("slow_lenient", "slow_lenient"),
]


def used_names():
    names = set()
    for name in ("claims.json", "demo_claims.json"):
        names |= {c["patient_name"] for c in json.loads((DATA_DIR / name).read_text(encoding="utf-8"))}
    for name in ("eval.json", "eval_claude.json", "eval_v2.json"):
        path = DATA_DIR / name
        if path.exists():
            names |= {r["claim"]["patient_name"] for r in json.loads(path.read_text(encoding="utf-8"))["results"]}
    return names


def build():
    rng = random.Random(SEED)
    taken = used_names()
    names = [n for n in generate.make_names(rng, 400) if n[0] not in taken]
    plan = list(PLAN)
    rng.shuffle(plan)
    claims = []
    for n, (insurer_key, scenario) in enumerate(plan):
        claim = generate.build_claim(
            rng, names, f"CLM-{FIRST_ID + n}", insurer_key, scenario, generate.CLAIM_TYPES[n % 2],
            date(2026, 12, 14) + timedelta(days=rng.randint(0, 3)),
        )
        claim["expected_pattern"] = scenario
        claims.append(claim)
    claims = generate.strip_internal(claims)
    failures = generate.validate_all([], claims)
    if failures:
        sys.exit("Worklist claims failed validation:\n  " + "\n  ".join(failures))
    return claims


def main():
    claims = build()
    OUT.write_text(json.dumps(claims, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in claims:
        print(f"{c['claim_id']}  {c['insurer'][:26]:27}{c['expected_pattern']:13}{c['procedure'][:44]:45}Rs {c['amount']:,}")
    print(f"Wrote {len(claims)} claims to data/{OUT.name}")


if __name__ == "__main__":
    main()
