"""Put the demo back to its starting state.

Deletes any demo claims (CLM-2001 to CLM-2010) and worklist claims (CLM-5001 to CLM-5012) whose outcomes
were logged, every lesson (LESSON-...) and every logged appeal result (APPEAL-...) from the "city-hospital"
bank, empties data/predictions.json, and clears the cached insurer summaries in .cache/ and the cached
worklist reviews in data/worklist_cache.json. The 60 seeded past claims are not touched.

Run:  python reset_demo.py
"""

import shutil
import sys

import agent
import worklist

DEMO_IDS = [f"CLM-{n}" for n in range(2001, 2011)]
WORKLIST_IDS = [f"CLM-{n}" for n in range(5001, 5013)]  # the pending claims of the daily worklist
EXPECTED_COUNT = 60


def reset():
    """Do the reset. Returns {"before", "deleted", "predictions_cleared", "worklist_cleared", "count", "expected"}.
    Also used by server.py. "worklist_cleared" is the number of cached worklist reviews removed.

    "before" and "count" are every document in the bank, claims and lessons together.
    """
    before = agent.bank_documents()
    deleted = agent.delete_claims(DEMO_IDS + WORKLIST_IDS, lessons=True)
    predictions = len(agent._load_predictions())
    agent.PREDICTIONS_FILE.unlink(missing_ok=True)
    agent.clear_summary_cache()
    shutil.rmtree(agent.SUMMARY_CACHE_FILE.parent, ignore_errors=True)
    return {"before": before, "deleted": deleted, "predictions_cleared": predictions,
            "worklist_cleared": worklist.clear_cache(),
            "count": agent.bank_documents(), "expected": EXPECTED_COUNT}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    result = reset()
    print(f"Bank '{agent.BANK_ID}' held {result['before']} documents (claims and lessons).")
    print(f"Deleted logged demo claims, lessons and appeal results: {', '.join(result['deleted']) if result['deleted'] else 'none found'}")
    print(f"Cleared {result['predictions_cleared']} saved predictions, {result['worklist_cleared']} cached worklist reviews "
          "and .cache/ (insurer summaries are rebuilt on next use).")
    print(f"Final count: {result['count']} documents.")
    if result["count"] != EXPECTED_COUNT:
        print(f"WARNING: expected {EXPECTED_COUNT}. Something other than the demo claims and lessons was added or removed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
