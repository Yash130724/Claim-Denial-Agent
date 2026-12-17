"""reset_demo.reset: removes what the demo created and reports the counts."""

import json

import agent
import reset_demo

SEEDED = [(f"CLM-{1001 + i}", ["Dhruvtara Health Insurance"]) for i in range(60)]


def test_reset_returns_the_expected_counts(hindsight):
    fake = hindsight(documents=SEEDED + [("CLM-2002", ["Dhruvtara Health Insurance"]),
                                         ("CLM-2008", ["Dhruvtara Health Insurance"]),
                                         ("LESSON-CLM-2008", ["Dhruvtara Health Insurance", "lesson"]),
                                         ("APPEAL-CLM-2002", ["Dhruvtara Health Insurance", "appeal"])])
    agent.PREDICTIONS_FILE.write_text(json.dumps({"CLM-2002": {}, "CLM-2008": {}, "CLM-2010": {}}), encoding="utf-8")
    agent.SUMMARY_CACHE_FILE.parent.mkdir()
    agent.SUMMARY_CACHE_FILE.write_text("{}", encoding="utf-8")

    result = reset_demo.reset()

    assert result == {"before": 64, "deleted": ["APPEAL-CLM-2002", "CLM-2002", "CLM-2008", "LESSON-CLM-2008"],
                      "predictions_cleared": 3, "worklist_cleared": 0, "count": 60, "expected": 60}
    assert sorted(fake.deleted) == result["deleted"]
    assert not agent.PREDICTIONS_FILE.exists() and not agent.SUMMARY_CACHE_FILE.parent.exists()
    assert agent.track_record()["predictions"] == 0


def test_reset_on_a_clean_bank_deletes_nothing(hindsight):
    fake = hindsight(documents=SEEDED)
    result = reset_demo.reset()
    assert result == {"before": 60, "deleted": [], "predictions_cleared": 0, "worklist_cleared": 0,
                      "count": 60, "expected": 60}
    assert fake.deleted == []


def test_reset_never_deletes_a_seeded_claim(hindsight):
    fake = hindsight(documents=SEEDED + [("CLM-2010", ["Vatsalya Health Insurance"])])
    reset_demo.reset()
    assert fake.deleted == ["CLM-2010"]
    assert reset_demo.DEMO_IDS == [f"CLM-{n}" for n in range(2001, 2011)]


def test_claims_learned_does_not_count_lessons_or_appeal_results(hindsight):
    hindsight(documents=SEEDED + [("LESSON-CLM-2008", ["Dhruvtara Health Insurance", "lesson"]),
                                  ("APPEAL-CLM-2002", ["Dhruvtara Health Insurance", "appeal"])])
    assert agent.claims_learned() == 60 and agent.bank_documents() == 62


def test_reset_clears_the_worklist_cache_and_logged_worklist_claims(hindsight):
    import worklist
    fake = hindsight(documents=SEEDED + [("CLM-5003", ["Samudra Assurance"])])
    worklist.CACHE_FILE.write_text(json.dumps({"CLM-5001": {}, "CLM-5003": {}}), encoding="utf-8")
    result = reset_demo.reset()
    assert result["worklist_cleared"] == 2 and result["deleted"] == ["CLM-5003"] and result["count"] == 60
    assert not worklist.CACHE_FILE.exists() and fake.deleted == ["CLM-5003"]
    assert worklist.snapshot()["summary"]["reviewed"] == 0
    assert reset_demo.WORKLIST_IDS == worklist.claim_ids() == [f"CLM-{n}" for n in range(5001, 5013)]
