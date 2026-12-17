"""Seed the "city-hospital" Hindsight bank with the past claims.

Each claim in data/claims.json is retained as a short narrative with
document_id = claim_id. Claims already in the bank are skipped, so the
script is safe to re-run.

Run:  python data/seed.py
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from hindsight_client import Hindsight

sys.stdout.reconfigure(encoding="utf-8")

BANK_ID = "city-hospital"
BANK_NAME = "City Hospital"
MISSION = (
    "Prevent health insurance claim denials for this Indian hospital's billing desk. "
    "Remember every past claim: the insurer and TPA, policy type, diagnosis and "
    "procedure, documents attached, the outcome, the denial or deduction reason, and "
    "the fix that got it paid. Track each insurer's repeating denial patterns so new "
    "cashless and reimbursement claims can be checked against them before submission."
)
DATA_DIR = Path(__file__).parent

OUTCOME_TEXT = {
    "approved": "approved cleanly with no queries",
    "approved_after_query": "approved after the TPA raised queries",
    "partially_approved": "partially approved with deductions",
    "denied": "denied",
}


def rupees(amount):
    return f"Rs {amount:,}"


def narrative(c):
    parts = [
        f"Claim {c['claim_id']}: {c['claim_type']} claim for {c['patient_name']}, age {c['patient_age']}, "
        f"under a {c['policy_type']} with {c['insurer']} (TPA: {c['tpa']}).",
        f"Diagnosis: {c['diagnosis']}. Procedure: {c['procedure']}. Amount claimed: {rupees(c['amount'])}.",
        f"Documents attached: {', '.join(c['documents_attached'])}.",
        c["notes"],
        f"Outcome: {OUTCOME_TEXT.get(c['outcome'], c['outcome'])}.",
    ]
    if c.get("denial_reason"):
        parts.append(f"Reason given by the insurer: {c['denial_reason']}")
    if c.get("fix_applied"):
        parts.append(f"Fix applied by the billing desk: {c['fix_applied']}")
    parts.append(f"Final result: {c['final_result']}")
    return " ".join(parts)


def ensure_bank(client):
    try:
        client.get_bank_config(BANK_ID)
        print(f"Bank '{BANK_ID}' already exists.")
    except Exception as exc:
        if getattr(exc, "status", None) != 404:
            raise
        client.create_bank(bank_id=BANK_ID, name=BANK_NAME, mission=MISSION, retain_mission=MISSION)
        print(f"Bank '{BANK_ID}' created with the claim-denial mission.")


def retained_ids(client):
    ids, offset = set(), 0
    while True:
        page = client.list_documents(BANK_ID, limit=100, offset=offset)
        ids.update(d.id for d in page.items)
        offset += len(page.items)
        if not page.items or offset >= page.total:
            return ids


def main():
    load_dotenv(DATA_DIR.parent / ".env")
    api_key = os.getenv("HINDSIGHT_API_KEY")
    if not api_key:
        sys.exit("HINDSIGHT_API_KEY is not set in .env")
    base_url = os.getenv("HINDSIGHT_BASE_URL", "https://api.hindsight.ai")
    claims = json.loads((DATA_DIR / "claims.json").read_text(encoding="utf-8"))

    with Hindsight(base_url=base_url, api_key=api_key) as client:
        ensure_bank(client)
        done = retained_ids(client)
        args = sys.argv[1:]
        force = "--force" in args  # re-retain everything; same document_id replaces the old copy
        todo = [c for c in claims if force or c["claim_id"] not in done]
        already = len(claims) - len(todo)
        only = {a for a in args if a != "--force"}  # optional: python data/seed.py CLM-1001 CLM-1002
        if only:
            todo = [c for c in todo if c["claim_id"] in only]
            print(f"Limiting this run to: {', '.join(sorted(only))}")
        print(f"{len(claims)} claims in file, {already} already retained, {len(todo)} to retain.")

        failed = []
        started = time.perf_counter()
        for n, c in enumerate(todo, 1):
            try:
                t0 = time.perf_counter()
                client.retain(
                    bank_id=BANK_ID,
                    content=narrative(c),
                    context="past insurance claim record",
                    document_id=c["claim_id"],
                    timestamp=f"{c['admission_date']}T10:00:00+05:30",
                    tags=[c["insurer"]],
                    # comes back on every recalled fact, so the agent need not guess the outcome from wording
                    metadata={"claim_id": c["claim_id"], "outcome": c["outcome"], "procedure": c["procedure"]},
                )
                print(f"[{n}/{len(todo)}] retained {c['claim_id']} ({c['insurer']}, {c['outcome']}) "
                      f"in {time.perf_counter() - t0:.1f}s")
            except Exception as exc:
                failed.append(c["claim_id"])
                print(f"[{n}/{len(todo)}] FAILED {c['claim_id']}: {type(exc).__name__}: {str(exc)[:200]}")

        print(f"\nDone in {time.perf_counter() - started:.0f}s: "
              f"{len(todo) - len(failed)} retained, {len(failed)} failed.")
        if failed:
            print("Failed:", ", ".join(failed), "- re-run to retry them.")
            sys.exit(1)


if __name__ == "__main__":
    main()
