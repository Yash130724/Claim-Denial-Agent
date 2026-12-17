"""The drafter: the recommendation is decided from counts, and a bad draft is rejected and written again."""

import json
from types import SimpleNamespace

import pytest

import agent


def counts(succeeded, partly, failed):
    return {"succeeded": succeeded, "partly": partly, "failed": failed, "total": succeeded + partly + failed}


@pytest.mark.parametrize("c, expected", [
    (counts(0, 0, 0), "no history"),
    (counts(1, 0, 0), "no history"),            # one attempt is too few, even a success
    (counts(0, 0, 1), "no history"),
    (counts(2, 0, 0), "appeal"),
    (counts(3, 0, 2), "appeal"),                # more than half succeeded
    (counts(1, 0, 1), "appeal with caution"),   # exactly half is not a majority either way
    (counts(2, 1, 2), "appeal with caution"),
    (counts(0, 2, 0), "appeal with caution"),
    (counts(2, 0, 2), "appeal with caution"),
    (counts(1, 0, 2), "unlikely to succeed"),   # more than half failed
    (counts(3, 0, 6), "unlikely to succeed"),
    (counts(0, 0, 2), "unlikely to succeed"),
])
def test_recommendation_thresholds(c, expected):
    recommendation, why = agent._recommend(c, "Samudra Assurance")
    assert recommendation == expected
    if expected == "no history":
        assert "too few to judge" in why
    else:
        assert why.startswith(f"In {c['total']} recalled past attempts with Samudra Assurance")


def test_rupees_use_indian_grouping():
    assert [agent.rupees_indian(n) for n in (500, 90050, 226350, 1500000, 12345678)] == \
        ["Rs 500", "Rs 90,050", "Rs 2,26,350", "Rs 15,00,000", "Rs 1,23,45,678"]


ALLOWED = ["Rs 2,26,350", "Rs 7,50,000", "Rs 11,000"]


@pytest.mark.parametrize("draft, altered", [
    ("The amount claimed is Rs 2,26,350 against Rs 7,50,000.", []),
    ("The amount claimed is Rs 226,350.", ["Rs 226,350"]),
    ("The amount claimed is Rs. 2,26,350.", ["Rs. 2,26,350"]),
    ("The amount claimed is INR 2,26,350.", ["INR 2,26,350"]),
    ("We request Rs 2,26,3500 in full.", ["Rs 2,26,3500"]),
    ("A deduction of Rs 40,000 was applied.", ["Rs 40,000"]),
    ("No amounts here.", []),
])
def test_altered_rupee_amounts_are_found(draft, altered):
    assert agent._amounts_altered(draft, ALLOWED) == altered


class FakeClaude:
    """anthropic.Anthropic stand-in: returns the queued drafts in order (an Exception is raised instead)."""

    def __init__(self, queue):
        self.queue, self.models = list(queue), []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, model, **kwargs):
        self.models.append(model)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        text = json.dumps({"draft": item, "enclosures": ["Discharge summary", " "]})
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


@pytest.fixture
def writer(monkeypatch):
    def install(queue, groq=None):
        fake = FakeClaude(queue)
        monkeypatch.setattr(agent.anthropic, "Anthropic", lambda **kwargs: fake)
        monkeypatch.setattr(agent, "Groq", lambda **kwargs: object())

        def groq_call(client, messages, json_mode, status):
            fake.models.append("groq")
            if groq is None:
                raise RuntimeError("Groq is down")
            return "Here it is: " + json.dumps({"draft": groq, "enclosures": []}), None, "groq-model"

        monkeypatch.setattr(agent, "_groq_call", groq_call)
        return fake
    return install


GOOD = "We request you to settle the amount claimed, Rs 2,26,350."
FORBIDDEN = ["CLM-1047", "Meena Pillai"]


def write():
    return agent._write_draft("system", "user", FORBIDDEN, ALLOWED)


def test_a_good_draft_is_accepted_first_time(writer):
    fake = writer([GOOD])
    data, model = write()
    assert data == {"draft": GOOD, "enclosures": ["Discharge summary"]}
    assert model == agent.CLAUDE_WRITER_MODEL and fake.models == [agent.CLAUDE_WRITER_MODEL]


def test_a_draft_naming_another_claim_is_rejected_and_rewritten(writer):
    fake = writer(["As in claim CLM-1047, please settle Rs 2,26,350.", GOOD])
    data, model = write()
    assert data["draft"] == GOOD and len(fake.models) == 2


def test_a_draft_naming_another_patient_is_rejected(writer):
    fake = writer(["Like the case of meena pillai, please settle.", GOOD])
    assert write()[0]["draft"] == GOOD and len(fake.models) == 2


def test_a_draft_altering_a_rupee_amount_is_rejected_and_rewritten(writer):
    fake = writer(["Please settle Rs 226,350.", GOOD])
    assert write()[0]["draft"] == GOOD and len(fake.models) == 2


def test_an_empty_draft_is_rejected(writer):
    fake = writer(["  ", GOOD])
    assert write()[0]["draft"] == GOOD and len(fake.models) == 2


def test_writer_order_is_writer_twice_then_review_model_then_groq(writer):
    bad = "Please settle Rs 226,350."
    fake = writer([bad, RuntimeError("overloaded"), bad], groq=GOOD)
    data, model = write()
    assert fake.models == [agent.CLAUDE_WRITER_MODEL, agent.CLAUDE_WRITER_MODEL, agent.CLAUDE_MODEL, "groq"]
    assert data["draft"] == GOOD and model == "groq-model"


def test_no_draft_when_every_writer_fails_or_is_rejected(writer):
    bad = "As in CLM-1047."
    fake = writer([bad, bad, bad], groq=bad)
    assert write() == (None, None) and len(fake.models) == 4


def test_fixed_amounts_come_from_the_claim_and_the_insurer_reason():
    claim = {"amount": 226350, "sum_insured": 750000, "room_rent_per_day": 11000, "notes": "Cap of Rs 5,000 per day."}
    amounts = agent._fixed_amounts(claim, "Deduction of Rs. 40000 applied; sum insured Rs 7,50,000.")
    assert list(amounts.values()) == ["Rs 2,26,350", "Rs 7,50,000", "Rs 11,000", "Rs 5,000", "Rs 40,000"]
