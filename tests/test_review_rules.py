"""review_claim: the backed-reasons rule, the cold start rule, and the claim's own record being left out."""

import agent
from conftest import fact, make_claim, past_denials, raw_answer


def reasons(result):
    return [(r["reason"], r["claim_ids"], bool(r.get("general"))) for r in result["likely_reasons"]]


# ---- where history exists: a reason needs a backing past claim

def test_backed_reason_is_kept_and_unbacked_reason_is_dropped(hindsight, answers):
    hindsight(facts=past_denials(3))
    calls = answers(memory=raw_answer("high", [("Room rent above the cap", ["CLM-1001"]),
                                               ("Waiting period may apply", [])]))
    result = agent.review_claim(make_claim(), save=False)
    assert result["cold_start"] is False
    assert reasons(result) == [("Room rent above the cap", ["CLM-1001"], False)]
    assert result["dropped_reasons"] == ["Waiting period may apply"]
    assert calls == [{"kind": "memory", "require_backing": True, "allowed": {"CLM-1001", "CLM-1002", "CLM-1003"}}]


def test_a_reason_backed_only_by_an_invented_claim_id_is_dropped(hindsight, answers):
    hindsight(facts=past_denials(3))
    answers(memory=raw_answer("high", [("Room rent above the cap", ["CLM-7777"])], cited=["CLM-7777", "CLM-1002"]))
    result = agent.review_claim(make_claim(), save=False)
    assert result["likely_reasons"] == []
    assert [c["claim_id"] for c in result["cited_claims"]] == ["CLM-1002"]


def test_every_backing_claim_is_shown_as_a_citation_with_its_outcome(hindsight, answers):
    hindsight(facts=past_denials(3))
    answers(memory=raw_answer("high", [("Room rent above the cap", ["CLM-1001", "CLM-1002"])]))
    result = agent.review_claim(make_claim(), save=False)
    assert [(c["claim_id"], c["outcome"]) for c in result["cited_claims"]] == [("CLM-1001", "denied"), ("CLM-1002", "denied")]


def test_no_memory_review_calls_neither_hindsight_nor_the_backing_rule(answers):
    calls = answers(general=raw_answer("medium", [("Room rent looks high", [])]))
    result = agent.review_claim(make_claim(), use_memory=False, save=False)  # the real Hindsight would raise
    assert reasons(result) == [("Room rent looks high", [], False)]
    assert calls[0]["require_backing"] is False and "cold_start" not in result


# ---- cold start: fewer than 3 past claims recalled for the insurer

def test_cold_start_with_nothing_recalled_uses_the_general_check(hindsight, answers):
    fake = hindsight(facts=[])
    calls = answers(general=raw_answer("high", [("Room rent above the usual cap", [])], fixes=["Check the cap"]))
    result = agent.review_claim(make_claim(), save=False)
    assert result["cold_start"] is True
    assert reasons(result) == [("Room rent above the usual cap", [], True)]
    assert result["risk_level"] == "high"  # the general reasons set the risk level
    assert result["dropped_reasons"] == [] and result["cited_claims"] == []
    assert [c["kind"] for c in calls] == ["general"]
    assert fake.reflects == []  # nothing recalled, so nothing to reason over


def test_cold_start_keeps_backed_reasons_and_adds_general_ones(hindsight, answers):
    hindsight(facts=past_denials(2))
    calls = answers(
        memory=raw_answer("medium", [("Room rent above the cap", ["CLM-1001"]), ("Policy is new", [])], cited=["CLM-1001"]),
        general=raw_answer("high", [("Room rent is high for this policy", []),
                                    ("Pre-existing disease waiting period not complete", [])]))
    result = agent.review_claim(make_claim(), save=False)
    assert result["cold_start"] is True
    assert reasons(result) == [
        ("Room rent above the cap", ["CLM-1001"], False),  # backed by a recalled claim: no label
        ("Policy is new", [], True),                        # unbacked, kept in a cold start
        ("Pre-existing disease waiting period not complete", [], True),  # from the general check
    ]  # the general check's room rent reason repeats a backed one and is not listed twice
    assert result["risk_level"] == "high"  # the higher of the two
    assert [c["claim_id"] for c in result["cited_claims"]] == ["CLM-1001"]
    assert [(c["kind"], c["require_backing"]) for c in calls] == [("memory", False), ("general", False)]


def test_cold_start_does_not_lower_the_risk_the_past_claims_support(hindsight, answers):
    hindsight(facts=past_denials(2))
    answers(memory=raw_answer("high", [("Room rent above the cap", ["CLM-1001"])]), general=raw_answer("low"))
    assert agent.review_claim(make_claim(), save=False)["risk_level"] == "high"


def test_three_recalled_claims_is_not_a_cold_start(hindsight, answers):
    hindsight(facts=past_denials(3))
    calls = answers(memory=raw_answer("low"), general=raw_answer("high", [("Anything", [])]))
    result = agent.review_claim(make_claim(), save=False)
    assert result["cold_start"] is False and result["likely_reasons"] == [] and result["risk_level"] == "low"
    assert [c["kind"] for c in calls] == ["memory"]


def test_the_threshold_is_three_and_the_label_is_fixed():
    assert agent.COLD_START_BELOW == 3
    assert agent.GENERAL_LABEL == "General check, no history with this insurer yet"


def test_merge_cold_start_units():
    general = agent._check_answer(raw_answer("medium", [("2D echo report missing", []), ("Odd billing", [])],
                                             missing=["2D echo report"], fixes=["Attach it"]), set(), False)
    memory = agent._check_answer(raw_answer("low", [("Echocardiography report not attached", ["CLM-1"]),
                                                    ("odd billing", [])], missing=["2d echo report"]), {"CLM-1"}, False)
    merged = agent.merge_cold_start(memory, general)
    assert [(r["reason"], r.get("general", False)) for r in merged["likely_reasons"]] == [
        ("Echocardiography report not attached", False), ("odd billing", True)]
    assert merged["risk_level"] == "medium" and merged["missing_items"] == ["2d echo report"]
    assert merged["fixes"] == ["Attach it"]
    assert agent.merge_cold_start(None, None) is None
    assert agent.merge_cold_start(memory, None)["risk_level"] == "low"


# ---- the claim under review is never its own evidence

def test_own_claim_is_excluded_from_past_claims_and_citations(hindsight, answers):
    own = fact("CLM-9001", "The claim was denied because the 2D echo report was missing.", "Denied",
               "Permanent pacemaker implantation")
    fake = hindsight(facts=past_denials(3) + [own])
    calls = answers(memory=raw_answer("high", [("Denied before", ["CLM-9001"]), ("Room rent above cap", ["CLM-1001"])],
                                      cited=["CLM-9001", "CLM-1001"]))
    result = agent.review_claim(make_claim(), save=False)
    assert "CLM-9001" not in {c["claim_id"] for c in result["past_claims"]}
    assert "CLM-9001" not in calls[0]["allowed"]
    assert [c["claim_id"] for c in result["cited_claims"]] == ["CLM-1001"]
    assert reasons(result) == [("Room rent above cap", ["CLM-1001"], False)]
    assert result["missing_documents"] == []  # its own earlier denial does not feed the document check
    assert "ignore any earlier record of CLM-9001" in fake.reflects[0]


def test_lessons_and_appeal_results_are_not_past_claims(hindsight, answers):
    extra = [fact("LESSON-CLM-2008", "Lesson from CLM-2008: the claim was denied.", "Denied", claim_id="CLM-2008"),
             fact("APPEAL-CLM-2003", "The appeal was rejected.", "Denied"),
             fact(None, "An observation with no document.", "Denied", type="observation")]
    hindsight(facts=past_denials(3) + extra)
    answers(memory=raw_answer("low"))
    result = agent.review_claim(make_claim(), save=False)
    assert [c["claim_id"] for c in result["past_claims"]] == ["CLM-1001", "CLM-1002", "CLM-1003"]
    assert [lesson["claim_id"] for lesson in result["lessons"]] == ["CLM-2008"]


def test_own_lesson_is_not_applied_to_the_claim_it_came_from(hindsight, answers):
    own_lesson = fact("LESSON-CLM-9001", "Lesson from CLM-9001.", claim_id="CLM-9001", documents="2D echo report",
                      procedure_group="cardiac")
    hindsight(facts=past_denials(3), lesson_facts=[own_lesson])
    answers(memory=raw_answer("low"))
    result = agent.review_claim(make_claim(), save=False)
    assert result["lessons"] == [] and result["risk_level"] == "low"
