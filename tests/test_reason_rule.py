"""The reason-matching rule (agent.reason_category / reason_correct / expected_reason)."""

import pytest

import agent


@pytest.mark.parametrize("text, category", [
    ("Room rent is above the policy cap", "room_rent"),
    ("Proportionate deduction is likely", "room_rent"),
    ("Pre-existing disease waiting period not complete", "waiting_period"),
    ("Hypertension is a PED", "waiting_period"),
    ("The insurer usually raises a query first", "insurer_query"),
    ("2D echo report is not attached", "missing_document"),
    ("A consent form is missing", "missing_document"),
    ("The surgeon's fee looks high", "other"),
    ("", "other"),
])
def test_reason_category(text, category):
    assert agent.reason_category(text) == category


def test_categories_are_checked_in_order():
    # room rent is checked before the waiting period, and both before documents
    assert agent.reason_category("Room rent query during the waiting period") == "room_rent"
    assert agent.reason_category("Waiting period query: discharge summary missing") == "waiting_period"


def result(reasons=(), missing=()):
    return {"likely_reasons": [{"reason": r} for r in reasons], "missing_items": list(missing)}


def test_only_the_first_reason_counts():
    r = result(["The insurer asks for clarification", "Room rent above cap"])
    assert agent.primary_category(r) == "insurer_query"
    assert agent.reason_correct(r, "insurer_query")
    assert not agent.reason_correct(r, "room_rent")


def test_expected_none_needs_no_reasons():
    assert agent.reason_correct(result(), "none")
    assert not agent.reason_correct(result(["Room rent above cap"]), "none")
    assert agent.primary_category(result()) == "none"


def test_missing_document_matches_on_the_document_named():
    wanted = "missing_document:2D echo report"
    assert agent.reason_correct(result(["2D echo report is not attached"]), wanted)
    assert agent.reason_correct(result(["Room rent above cap"], missing=["Echocardiography report"]), wanted)
    assert not agent.reason_correct(result(["Coronary angiogram report is missing"]), wanted)
    assert not agent.reason_correct(result(), wanted)


def test_unclassifiable_reason_matches_no_category():
    r = result(["The surgeon's fee looks high"])
    assert agent.primary_category(r) == "other"
    for expected in ("room_rent", "waiting_period", "insurer_query", "missing_document:2D echo report", "none"):
        assert not agent.reason_correct(r, expected)


def test_expected_reason_from_an_outcome():
    assert agent.expected_reason({"denial_reason": ""}, "low") == "none"
    assert agent.expected_reason({"denial_reason": "anything"}, "medium") == "insurer_query"
    assert agent.expected_reason({"denial_reason": "Room rent exceeded the cap"}, "high") == "room_rent"
    assert agent.expected_reason({"denial_reason": "2D echo report not submitted"}, "high") == \
        "missing_document:2D echo report not submitted"


def test_expected_reason_is_none_when_it_cannot_be_classified():
    assert agent.expected_reason({"denial_reason": "Treatment not medically necessary"}, "high") is None
    assert agent.expected_reason({"denial_reason": ""}, "high") is None
    assert agent.expected_reason({"denial_reason": "A form was missing"}, "high") is None  # no known document named


@pytest.mark.parametrize("outcome, risk", [
    ("Approved", "low"), ("Approved after query", "medium"), ("Partially approved", "high"),
    ("Denied", "high"), ("Pending", None),
])
def test_expected_risk(outcome, risk):
    assert agent.expected_risk(outcome) == risk
