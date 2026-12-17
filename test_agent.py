"""Run the 5 demo claims through the agent with memory on and off, side by side.

Run:  python test_agent.py
"""

import json
import sys
import textwrap
from pathlib import Path

from agent import review_claim

sys.stdout.reconfigure(encoding="utf-8")

# the risk level each pattern should produce
EXPECTED_RISK = {
    "room_rent": "high",      # large proportionate deduction
    "cardiac_docs": "high",   # denied for a missing document
    "ped_waiting": "high",    # denied under the waiting period
    "slow_lenient": "medium", # paid, but only after queries and delay
    "clean": "low",           # approved cleanly
}
WIDTH = 58


def column(result):
    lines = [f"risk_level: {result['risk_level'].upper()}"]
    lines.append("likely_reasons:")
    lines += [f"  - {r['reason']}" + (f" [{', '.join(r['claim_ids'])}]" if r["claim_ids"] else "")
              for r in result["likely_reasons"]] or ["  (none)"]
    if result.get("dropped_reasons"):
        lines.append(f"  (dropped, no backing claim: {len(result['dropped_reasons'])})")
    for key in ("fixes", "missing_items"):
        lines.append(f"{key}:")
        lines += [f"  - {item}" for item in result[key]] or ["  (none)"]
    lines.append("cited_claims:")
    lines += [f"  - {c['claim_id']}: {c['reason']}" for c in result["cited_claims"]] or ["  (none)"]
    wrapped = []
    for line in lines:
        wrapped += textwrap.wrap(line, WIDTH, subsequent_indent="    ") or [""]
    return wrapped


def side_by_side(left, right):
    for i in range(max(len(left), len(right))):
        a = left[i] if i < len(left) else ""
        b = right[i] if i < len(right) else ""
        print(f"{a:<{WIDTH}} | {b}")


def main():
    demo = json.loads((Path(__file__).parent / "data" / "demo_claims.json").read_text(encoding="utf-8"))
    rows = []
    # CLM-2006/2007 show a pattern learned live in the demo, so they have no fixed expected risk
    for claim in [c for c in demo if c["expected_pattern"] in EXPECTED_RISK]:
        expected = EXPECTED_RISK[claim["expected_pattern"]]
        print("=" * (WIDTH * 2 + 3))
        print(f"{claim['claim_id']}  {claim['insurer']}  |  {claim['procedure']}  |  "
              f"pattern: {claim['expected_pattern']}  ->  expected risk: {expected.upper()}")
        print("=" * (WIDTH * 2 + 3))
        results = {}
        for use_memory in (True, False):
            label = "memory ON" if use_memory else "memory OFF"
            results[use_memory] = review_claim(claim, use_memory=use_memory,
                                               status=lambda m, label=label: print(f"  [{label}] {m}"))
        on, off = results[True], results[False]
        print(f"{'MEMORY ON':<{WIDTH}} | MEMORY OFF")
        print(f"{'-' * WIDTH} | {'-' * WIDTH}")
        side_by_side(column(on), column(off))
        marked = ", ".join(f"{c['claim_id']} {c['outcome']}" for c in on["past_claims"])
        print(f"\n  past claims kept ({len(on['past_claims'])}): {marked}")
        print(f"  timings ON: {on['timings']}   "
              f"OFF: {off['timings']}   Groq prompt tokens ON/OFF: {on['groq_prompt_tokens']}/{off['groq_prompt_tokens']}\n")
        rows.append((claim, expected, on, off))

    print("=" * (WIDTH * 2 + 3))
    print(f"{'claim':<10}{'pattern':<14}{'expected':<10}{'memory ON':<18}{'memory OFF':<18}{'ON s':>7}{'OFF s':>7}")
    right = {True: 0, False: 0}
    for claim, expected, on, off in rows:
        cells = []
        for use_memory, res in ((True, on), (False, off)):
            ok = res["risk_level"] == expected
            right[use_memory] += ok
            cells.append(f"{res['risk_level']:<7}{'correct' if ok else 'WRONG':<11}")
        print(f"{claim['claim_id']:<10}{claim['expected_pattern']:<14}{expected:<10}{cells[0]}{cells[1]}"
              f"{on['timings']['total_s']:>7}{off['timings']['total_s']:>7}")
    print(f"\nMemory ON : {right[True]} of {len(rows)} correct")
    print(f"Memory OFF: {right[False]} of {len(rows)} correct")


if __name__ == "__main__":
    main()
