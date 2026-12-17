"""The document check, done in code (agent.check_documents / apply_document_check)."""

import agent
from conftest import INSURER, fact, make_claim, raw_answer

PACEMAKER = "Permanent pacemaker implantation"


def past(claim_id, text, outcome="denied", procedure=PACEMAKER):
    return {"claim_id": claim_id, "outcome": outcome, "facts": [text], "procedure": procedure}


ECHO_DENIAL = past("CLM-1001", "The claim was denied because the 2D echo report was missing.")


def test_flags_a_missing_document():
    found = agent.check_documents(make_claim(), [ECHO_DENIAL])
    assert found == [{"document": "2D echo report", "claim_ids": ["CLM-1001"], "lesson_ids": []}]


def test_ignores_a_document_that_is_attached():
    claim = make_claim(documents_attached=make_claim()["documents_attached"] + ["2D Echo report"])
    assert agent.check_documents(claim, [ECHO_DENIAL]) == []


def test_ignores_past_approvals_and_other_procedures():
    approved = past("CLM-1002", "Approved although the 2D echo report was missing.", outcome="approved")
    knee = past("CLM-1003", "Denied because the 2D echo report was missing.", procedure="Total knee replacement")
    assert agent.check_documents(make_claim(), [approved, knee]) == []


def test_a_document_only_mentioned_is_not_a_gap():
    mention = past("CLM-1004", "The 2D echo report showed an ejection fraction of 40%.")
    assert agent.check_documents(make_claim(), [mention]) == []


def test_never_lists_pre_authorisation_on_a_reimbursement_claim():
    preauth = past("CLM-1005", "Denied because the pre-authorisation request form was not submitted.")
    cashless = make_claim(documents_attached=["Discharge summary", "2D echo report"])
    reimbursement = make_claim(claim_type="Reimbursement", documents_attached=["Discharge summary", "2D echo report"])
    assert [m["document"] for m in agent.check_documents(cashless, [preauth])] == ["Pre-authorisation request"]
    assert agent.check_documents(reimbursement, [preauth]) == []


def test_review_strips_a_pre_authorisation_item_the_model_adds(hindsight, answers):
    hindsight(facts=[fact(f"CLM-100{i}", "The claim was approved in full.", "Approved", PACEMAKER) for i in range(3)])
    answers(memory=raw_answer(missing=["Pre-authorization request form", "Consent form"]))
    result = agent.review_claim(make_claim(claim_type="Reimbursement"), save=False)
    assert result["missing_items"] == ["Consent form"]


LESSON = {"claim_id": "CLM-2008", "text": "Check for the 2D echo report.", "documents": ["2D echo report"],
          "procedure_type": "pacemaker implantation", "procedure_group": "cardiac"}


def test_a_lesson_applies_across_the_procedure_group():
    angioplasty = make_claim(procedure="Coronary angioplasty with drug-eluting stent")
    found = agent.check_documents(angioplasty, [], lessons=[LESSON])
    assert found == [{"document": "2D echo report", "claim_ids": [], "lesson_ids": ["CLM-2008"]}]
    defibrillator = make_claim(procedure="Implantable cardioverter defibrillator (ICD) implantation")
    assert agent.check_documents(defibrillator, [], lessons=[LESSON])[0]["lesson_ids"] == ["CLM-2008"]


def test_a_lesson_does_not_apply_outside_the_group_or_when_attached():
    knee = make_claim(procedure="Total knee replacement")
    assert agent.check_documents(knee, [], lessons=[LESSON]) == []
    has_echo = make_claim(documents_attached=["2D echo report"])
    assert agent.check_documents(has_echo, [], lessons=[LESSON]) == []


def test_a_past_denial_does_not_cross_procedure_types_without_a_lesson():
    angioplasty = make_claim(procedure="Coronary angioplasty with drug-eluting stent")
    assert agent.check_documents(angioplasty, [ECHO_DENIAL]) == []


def test_apply_raises_the_risk_and_adds_the_reason_and_citation():
    answer = {"risk_level": "low", "likely_reasons": [], "fixes": [], "cited_claims": [],
              "missing_items": ["Consent form", "Echocardiography report"]}
    missing = agent.apply_document_check(make_claim(), [ECHO_DENIAL], answer)
    assert [m["document"] for m in missing] == ["2D echo report"]
    assert answer["risk_level"] == "high" and answer["risk_raised_from"] == "low"
    assert answer["missing_items"] == ["2D echo report", "Consent form"]  # document first, the repeat removed
    assert answer["likely_reasons"][0]["claim_ids"] == ["CLM-1001"]
    assert INSURER in answer["likely_reasons"][0]["reason"]
    assert [c["claim_id"] for c in answer["cited_claims"]] == ["CLM-1001"]


def test_apply_changes_nothing_when_nothing_is_missing():
    answer = {"risk_level": "low", "likely_reasons": [], "fixes": [], "cited_claims": [], "missing_items": []}
    assert agent.apply_document_check(make_claim(documents_attached=["2D echo report"]), [ECHO_DENIAL], answer) == []
    assert answer["risk_level"] == "low" and "risk_raised_from" not in answer
