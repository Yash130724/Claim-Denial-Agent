"""Lessons: retained when a logged outcome shows the saved prediction was wrong, and only then."""

import agent
from conftest import INSURER, fact, make_claim, past_denials, raw_answer


def predict(claim, risk, reason=None, missing=()):
    agent.save_prediction(claim, {"risk_level": risk, "likely_reasons": [{"reason": reason}] if reason else [],
                                  "missing_items": list(missing), "cited_claims": [], "model": "fake", "used_memory": True})


def lessons_in(fake):
    return [r for r in fake.retained if r["document_id"].startswith(agent.LESSON_PREFIX)]


DENIED = {"outcome": "Denied", "denial_reason": "2D echo report was not submitted with the claim."}


def test_lesson_on_wrong_risk(hindsight):
    fake, claim = hindsight(), make_claim()
    predict(claim, "low")
    saved = agent.log_outcome(claim, DENIED, refresh_summary=False)
    assert saved["prediction"]["predicted"] == "low" and saved["prediction"]["expected"] == "high"
    assert saved["prediction"]["risk_matched"] is False and saved["prediction"]["matched"] is False
    [lesson] = lessons_in(fake)
    assert lesson["document_id"] == "LESSON-CLM-9001"
    assert lesson["tags"] == [INSURER, "lesson"]
    assert "predicted low risk" in lesson["content"] and "2D echo report" in lesson["content"]
    assert lesson["metadata"]["wrong"] == "risk level"
    assert lesson["metadata"]["documents"] == "2D echo report"
    assert lesson["metadata"]["procedure_group"] == "cardiac"
    assert fake.retained[0]["document_id"] == "CLM-9001"  # the outcome itself is retained first


def test_lesson_on_wrong_reason_when_the_risk_was_right(hindsight):
    fake, claim = hindsight(), make_claim()
    predict(claim, "high", "Coronary angiogram report is not attached", missing=["Coronary angiogram report and CD"])
    saved = agent.log_outcome(claim, DENIED, refresh_summary=False)
    assert saved["prediction"]["risk_matched"] is True and saved["prediction"]["reason_matched"] is False
    assert saved["prediction"]["matched"] is False
    [lesson] = lessons_in(fake)
    assert "which was right, but flagged it for Coronary angiogram report is not attached" in lesson["content"]
    assert "actual reason: 2D echo report was not submitted with the claim" in lesson["content"]
    assert lesson["metadata"]["wrong"] == "primary reason"


def test_no_lesson_on_a_match(hindsight):
    fake, claim = hindsight(), make_claim()
    predict(claim, "high", "2D echo report is not attached", missing=["2D echo report"])
    saved = agent.log_outcome(claim, DENIED, refresh_summary=False)
    assert saved["prediction"]["matched"] is True and saved["prediction"]["lesson"] is None
    assert lessons_in(fake) == [] and len(fake.retained) == 1


def test_no_lesson_on_a_clean_approval_predicted_low(hindsight):
    fake, claim = hindsight(), make_claim()
    predict(claim, "low")
    assert agent.log_outcome(claim, "Approved", refresh_summary=False)["prediction"]["matched"] is True
    assert lessons_in(fake) == []


def test_no_lesson_without_a_saved_prediction(hindsight):
    fake = hindsight()
    saved = agent.log_outcome(make_claim(), DENIED, refresh_summary=False)
    assert saved["prediction"]["matched"] is None and lessons_in(fake) == []


def test_an_unclassifiable_reason_does_not_make_a_right_risk_wrong(hindsight):
    fake, claim = hindsight(), make_claim()
    predict(claim, "high", "Room rent above the cap")
    saved = agent.log_outcome(claim, {"outcome": "Denied", "denial_reason": "Treatment not medically necessary"},
                              refresh_summary=False)
    assert saved["prediction"]["reason_matched"] is None and saved["prediction"]["matched"] is True
    assert lessons_in(fake) == []


def test_track_record_counts(hindsight):
    hindsight()
    wrong, right, open_ = make_claim(), make_claim(claim_id="CLM-9002"), make_claim(claim_id="CLM-9003")
    predict(wrong, "low"); predict(right, "low"); predict(open_, "medium")
    agent.log_outcome(wrong, DENIED, refresh_summary=False)
    agent.log_outcome(right, "Approved", refresh_summary=False)
    track = agent.track_record()
    assert (track["predictions"], track["outcomes_logged"], track["compared"], track["matched"]) == (3, 2, 2, 1)
    assert [entry["claim_id"] for entry in track["lessons"]] == ["CLM-9001"]


def test_review_saves_a_prediction_and_a_recalled_lesson_raises_the_risk(hindsight, answers):
    lesson = fact("LESSON-CLM-2008", "Lesson from CLM-2008.", claim_id="CLM-2008", lesson="Check for the 2D echo report.",
                  documents="2D echo report", procedure_type="pacemaker implantation", procedure_group="cardiac")
    hindsight(facts=past_denials(3, procedure="Total knee replacement"), lesson_facts=[lesson])
    answers(memory=raw_answer("low"))
    result = agent.review_claim(make_claim(procedure="Coronary angioplasty with stent"))
    assert result["risk_level"] == "high" and result["risk_raised_from"] == "low"
    assert result["likely_reasons"][0]["lesson_ids"] == ["CLM-2008"]
    saved = agent._load_predictions()["CLM-9001"]["prediction"]
    assert saved["risk_level"] == "high" and "2D echo report" in saved["primary_reason"]
