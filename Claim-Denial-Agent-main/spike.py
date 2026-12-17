"""Hindsight spike: bank -> mission -> retain 2 denials -> recall + reflect.

Also measures how long a retained fact takes to show up in recall.

Setup:  pip install hindsight-client python-dotenv
        put HINDSIGHT_API_KEY in .env (see .env.example)
Run:    python spike.py
"""

import os
import sys
import time
import uuid

from dotenv import load_dotenv
from hindsight_client import Hindsight

BANK_ID = "demo-hospital"
MISSION = (
    "Prevent insurance claim denials for this hospital's billing desk. Remember "
    "every past denial: the insurer, procedure and codes, the denial reason, and "
    "the fix that got the claim paid, so future claims can be checked against them."
)
QUESTION = "Why were knee MRI and cardiac claims denied, and what fixed them?"
POLL_TIMEOUT_S = 120
POLL_INTERVAL_S = 1.0

load_dotenv()
api_key = os.getenv("HINDSIGHT_API_KEY")
if not api_key:
    sys.exit("HINDSIGHT_API_KEY is not set. Copy .env.example to .env and add your key.")
base_url = os.getenv("HINDSIGHT_BASE_URL", "https://api.hindsight.ai")

# Fresh claim ids per run, so the timing below never matches facts from an older run.
run = uuid.uuid4().hex[:6].upper()
denials = [
    {
        "document_id": f"claim-{run}-1",
        "content": (
            f"Claim CLM-{run}-1 to Northwind Mutual for a knee MRI (CPT 73721) was "
            "denied with reason code CO-197: prior authorization missing. Fix that "
            "worked: obtained a retroactive authorization number from the insurer and "
            "resubmitted with it in box 23; the claim was paid 12 days later."
        ),
    },
    {
        "document_id": f"claim-{run}-2",
        "content": (
            f"Claim CLM-{run}-2 to Bluepeak Health for a cardiac stress test "
            "(CPT 93015) was denied with reason code CO-11: diagnosis code does not "
            "support the procedure. It was billed with R07.9 (unspecified chest pain). "
            "Fix that worked: rebilled with I20.8 (other angina) plus the cardiologist's "
            "note attached; the claim was paid on appeal."
        ),
    },
]


def recall_hits(client, document_id):
    """Recall results that came from the given retained document."""
    response = client.recall(bank_id=BANK_ID, query=QUESTION, budget="low")
    return [r for r in response.results if r.document_id == document_id]


with Hindsight(base_url=base_url, api_key=api_key) as client:
    # 1. Bank + mission
    try:
        client.create_bank(bank_id=BANK_ID, name="Demo Hospital", mission=MISSION)
        print(f"Bank '{BANK_ID}' created with mission.")
    except Exception as exc:  # most likely: bank already exists from an earlier run
        print(f"create_bank failed ({type(exc).__name__}: {exc}); updating mission instead.")
        client.update_bank_config(BANK_ID, reflect_mission=MISSION, retain_mission=MISSION)
        print(f"Bank '{BANK_ID}' mission updated.")

    # 2. Retain two denials (synchronous: retain_async defaults to False)
    retain_started = retain_returned = None
    for d in denials:
        retain_started = time.perf_counter()
        result = client.retain(
            bank_id=BANK_ID,
            content=d["content"],
            context="claim denial record",
            document_id=d["document_id"],
        )
        retain_returned = time.perf_counter()
        print(
            f"Retained {d['document_id']} in {retain_returned - retain_started:.2f}s "
            f"(success={result.success}, items={result.items_count})"
        )

    # 3. Time from the LAST retain until its fact shows up in recall
    target = denials[-1]["document_id"]
    polls = 0
    appeared_at = None
    while time.perf_counter() - retain_returned < POLL_TIMEOUT_S:
        polls += 1
        if recall_hits(client, target):
            appeared_at = time.perf_counter()
            break
        time.sleep(POLL_INTERVAL_S)

    print("\n--- Retain -> recall latency ---")
    if appeared_at is None:
        print(f"Fact from {target} did NOT appear in recall within {POLL_TIMEOUT_S}s ({polls} polls).")
    else:
        print(f"From retain call sent     : {appeared_at - retain_started:.2f}s")
        print(f"From retain call returned : {appeared_at - retain_returned:.2f}s ({polls} recall poll(s))")

    # 4. Recall
    print(f"\n--- Recall: {QUESTION} ---")
    recalled = client.recall(bank_id=BANK_ID, query=QUESTION, budget="mid")
    if not recalled.results:
        print("(no results)")
    for r in recalled.results:
        print(f"- [{r.type}] {r.text}  (doc: {r.document_id})")

    # 5. Reflect
    print(f"\n--- Reflect: {QUESTION} ---")
    answer = client.reflect(bank_id=BANK_ID, query=QUESTION, budget="low")
    print(answer.text)
