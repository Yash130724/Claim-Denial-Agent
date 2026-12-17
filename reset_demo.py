"""Put the demo back to its starting state.

Deletes any demo claims whose outcomes were logged (CLM-2001 to CLM-2007) from the
"city-hospital" bank and clears the cached insurer summaries in .cache/.
The 60 seeded past claims are not touched.

Run:  python reset_demo.py
"""

import shutil
import sys

import agent

DEMO_IDS = [f"CLM-{n}" for n in range(2001, 2008)]
EXPECTED_COUNT = 60


def reset():
    """Do the reset. Returns {"before", "deleted", "count", "expected"}. Also used by server.py."""
    before = agent.claims_learned()
    deleted = agent.delete_claims(DEMO_IDS)
    agent.clear_summary_cache()
    shutil.rmtree(agent.SUMMARY_CACHE_FILE.parent, ignore_errors=True)
    return {"before": before, "deleted": deleted, "count": agent.claims_learned(), "expected": EXPECTED_COUNT}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    result = reset()
    print(f"Bank '{agent.BANK_ID}' held {result['before']} claims.")
    print(f"Deleted logged demo claims: {', '.join(result['deleted']) if result['deleted'] else 'none found'}")
    print("Cleared .cache/ (insurer summaries are rebuilt on next use).")
    print(f"Final count: {result['count']} claims.")
    if result["count"] != EXPECTED_COUNT:
        print(f"WARNING: expected {EXPECTED_COUNT}. Something other than CLM-2001 to CLM-2007 was added or removed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
