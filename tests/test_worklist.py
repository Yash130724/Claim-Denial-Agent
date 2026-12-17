"""Today's worklist: the sort order, the header total, the cache and the run. Reviews are faked."""

import json

import pytest

import agent
import worklist


def row(claim_id, risk, amount):
    return {"claim_id": claim_id, "risk_level": risk, "amount": amount}


def review_for(risks, calls=None):
    """A fake review: the risk level comes from the dict, by claim ID."""
    def review(claim):
        if calls is not None:
            calls.append(claim["claim_id"])
        risk = risks.get(claim["claim_id"], "low")
        if isinstance(risk, Exception):
            raise risk
        reasons = [{"reason": "Room rent above the cap", "claim_ids": ["CLM-1001"]},
                   {"reason": "Second reason", "claim_ids": []}] if risk == "high" else []
        return {"claim_id": claim["claim_id"], "insurer": claim["insurer"], "risk_level": risk,
                "likely_reasons": reasons, "missing_items": ["2D echo report"] if risk == "high" else [],
                "cited_claims": [], "used_memory": True, "model": "fake",
                "formatting_failed": risk == "failed"}
    return review


# ---- sorting

def test_rows_sort_by_risk_then_amount():
    rows = [row("A", "low", 900), row("B", "high", 100), row("C", None, 999), row("D", "medium", 500),
            row("E", "high", 700), row("F", "medium", 800), row("G", "low", 50)]
    assert [r["claim_id"] for r in worklist.sort_rows(rows)] == ["E", "B", "F", "D", "A", "G", "C"]


def test_unreviewed_claims_sort_last_and_ties_break_on_claim_id():
    rows = [row("CLM-5003", None, 10), row("CLM-5002", "low", 500), row("CLM-5001", "low", 500),
            row("CLM-5004", "unknown", 10_000)]
    assert [r["claim_id"] for r in worklist.sort_rows(rows)] == ["CLM-5001", "CLM-5002", "CLM-5004", "CLM-5003"]


def test_sorting_does_not_change_the_list_given():
    rows = [row("A", "low", 1), row("B", "high", 1)]
    worklist.sort_rows(rows)
    assert [r["claim_id"] for r in rows] == ["A", "B"]


# ---- the header total

def test_total_counts_only_high_risk_claims():
    rows = [row("A", "high", 226350), row("B", "high", 423250), row("C", "medium", 900000),
            row("D", "low", 50000), row("E", None, 70000)]
    assert worklist.summarise(rows) == {"pending": 5, "reviewed": 4, "high_risk": 2, "high_risk_amount": 649600,
                                        "high_risk_amount_text": "Rs 6,49,600"}


def test_total_is_zero_before_any_review_and_uses_indian_grouping():
    assert worklist.summarise([row("A", None, 500000)]) == {
        "pending": 1, "reviewed": 0, "high_risk": 0, "high_risk_amount": 0, "high_risk_amount_text": "Rs 0"}
    big = worklist.summarise([row("A", "high", 7500000), row("B", "high", 4845678)])
    assert big["high_risk_amount_text"] == "Rs 1,23,45,678"


# ---- the pending claims

def test_twelve_pending_claims_across_the_four_insurers():
    claims = worklist.pending_claims()
    assert [c["claim_id"] for c in claims] == [f"CLM-{n}" for n in range(5001, 5013)]
    assert len({c["insurer"] for c in claims}) == 4
    assert all("expected_pattern" not in c for c in claims)  # the label of how a claim was built never leaves the file


def test_pending_claims_are_not_seeded_demo_or_eval_claims():
    data = worklist.ROOT / "data"
    others = {c["claim_id"] for name in ("claims.json", "demo_claims.json")
              for c in json.loads((data / name).read_text(encoding="utf-8"))}
    others |= {r["claim"]["claim_id"] for r in json.loads((data / "eval_v2.json").read_text(encoding="utf-8"))["results"]}
    assert not others & set(worklist.claim_ids())


def test_about_half_the_pending_claims_have_a_gap():
    built = [c["expected_pattern"] for c in json.loads(worklist.CLAIMS_FILE.read_text(encoding="utf-8"))]
    gaps = [p for p in built if p in ("room_rent", "cardiac_docs", "ped_waiting")]
    assert len(gaps) == 6


# ---- running and caching

def test_snapshot_before_any_run():
    snap = worklist.snapshot()
    assert snap["summary"]["pending"] == 12 and snap["summary"]["reviewed"] == 0
    assert all(r["risk_level"] is None and r["review"] is None for r in snap["rows"])
    assert [r["amount"] for r in snap["rows"]] == sorted((r["amount"] for r in snap["rows"]), reverse=True)


def test_run_reviews_every_claim_and_sorts_the_result():
    events, calls = [], []
    risks = {"CLM-5003": "high", "CLM-5009": "high", "CLM-5002": "medium"}
    snap = worklist.run(on_event=events.append, review=review_for(risks, calls))
    assert sorted(calls) == worklist.claim_ids()
    assert [r["claim_id"] for r in snap["rows"][:3]] == ["CLM-5009", "CLM-5003", "CLM-5002"]  # high by amount, then medium
    assert [r["risk_level"] for r in snap["rows"]] == ["high", "high", "medium"] + ["low"] * 9
    amounts = {c["claim_id"]: c["amount"] for c in worklist.pending_claims()}
    assert snap["summary"]["high_risk"] == 2 and snap["summary"]["reviewed"] == 12
    assert snap["summary"]["high_risk_amount"] == amounts["CLM-5003"] + amounts["CLM-5009"]
    top = snap["rows"][0]
    assert top["primary_reason"] == "Room rent above the cap" and top["missing_documents"] == ["2D echo report"]
    assert top["review"]["risk_level"] == "high" and top["claim"]["claim_id"] == "CLM-5009"
    assert events[0] == {"start": {"total": 12, "done": 0}}
    assert [e["progress"]["done"] for e in events[1:]] == list(range(1, 13))


def test_results_are_cached_so_a_second_run_reviews_nothing():
    worklist.run(review=review_for({"CLM-5001": "high"}))
    calls, events = [], []
    snap = worklist.run(on_event=events.append, review=review_for({}, calls))
    assert calls == [] and events == [{"start": {"total": 12, "done": 12}}]
    assert snap["summary"]["high_risk"] == 1  # still the first run's result
    assert worklist.snapshot() == snap


def test_a_failed_review_is_reported_and_retried_on_the_next_run():
    events = []
    risks = {"CLM-5004": TimeoutError("memory timed out"), "CLM-5005": "failed"}
    snap = worklist.run(on_event=events.append, review=review_for(risks))
    failed = sorted(e["failed"]["claim_id"] for e in events if "failed" in e)
    assert failed == ["CLM-5004", "CLM-5005"] and snap["summary"]["reviewed"] == 10
    assert [r["claim_id"] for r in snap["rows"][-2:]] == ["CLM-5004", "CLM-5005"]  # not reviewed: last
    calls = []
    assert worklist.run(review=review_for({}, calls))["summary"]["reviewed"] == 12
    assert sorted(calls) == ["CLM-5004", "CLM-5005"]


def test_each_worklist_review_is_saved_as_a_prediction():
    worklist.run(review=review_for({"CLM-5001": "high"}))
    saved = agent._load_predictions()
    assert len(saved) == 12 and saved["CLM-5001"]["prediction"]["risk_level"] == "high"


def test_clearing_the_cache():
    worklist.run(review=review_for({}))
    assert worklist.clear_cache() == 12 and worklist.clear_cache() == 0
    assert worklist.snapshot()["summary"]["reviewed"] == 0


def test_only_one_run_at_a_time():
    def review(claim):
        with pytest.raises(RuntimeError, match="already running"):
            worklist.run(review=review_for({}))
        return review_for({})(claim)
    worklist.run(review=review, workers=1)


def test_the_server_routes_return_the_worklist(monkeypatch):
    import server
    monkeypatch.setattr(agent, "review_claim", lambda claim, use_memory=True, save=True, **kw: review_for({"CLM-5011": "high"})(claim))
    assert server.worklist_get()["summary"]["reviewed"] == 0
    response = server.worklist_run()

    async def read():
        return [json.loads(line) async for chunk in response.body_iterator for line in chunk.splitlines() if line]
    import asyncio
    events = asyncio.run(read())
    assert events[0] == {"start": {"total": 12, "done": 0}} and "result" in events[-1]
    assert events[-1]["result"]["rows"][0]["claim_id"] == "CLM-5011"
    assert server.worklist_get() == events[-1]["result"]
