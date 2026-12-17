"""Hindsight retry (server._with_retry) and the LLM fallback order (agent.format_answer, review_claim)."""

import json

import aiohttp
import pytest

import agent
import server
from conftest import make_claim, past_denials, raw_answer


# ---- Hindsight retry: one timeout recovers, two fail

@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(server.time, "sleep", lambda seconds: None)


def flaky(errors, value="ok"):
    calls = []

    def call():
        calls.append(1)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return value
    return call, calls


@pytest.mark.parametrize("error", [TimeoutError("timed out"), aiohttp.ClientConnectionError("dropped")])
def test_one_timeout_recovers(error):
    call, calls = flaky([error])
    notices = []
    assert server._with_retry(call, on_retry=notices.append) == "ok"
    assert len(calls) == 2 and notices == ["Memory did not respond in time. Trying once more"]


def test_two_timeouts_fail():
    call, calls = flaky([TimeoutError("first"), TimeoutError("second")])
    with pytest.raises(TimeoutError, match="second"):
        server._with_retry(call)
    assert len(calls) == 2


def test_other_errors_are_not_retried():
    call, calls = flaky([ValueError("bad request")])
    with pytest.raises(ValueError):
        server._with_retry(call)
    assert len(calls) == 1


def test_no_retry_when_the_first_call_works():
    call, calls = flaky([])
    assert server._with_retry(call) == "ok" and len(calls) == 1


# ---- LLM fallback order: Claude, Groq JSON mode, Groq plain text, then the recalled claims

GOOD = raw_answer("high", [("Room rent above the cap", ["CLM-1001"])])


@pytest.fixture
def llms(monkeypatch):
    """claude / groq_json / groq_text: each a value to return, or an Exception to raise. Returns the call log."""
    def install(claude, groq_json=None, groq_text=None):
        log = []
        monkeypatch.setattr(agent.anthropic, "Anthropic", lambda **kwargs: object())
        monkeypatch.setattr(agent, "Groq", lambda **kwargs: object())
        claude_queue = list(claude)

        def claude_call(client, system, user):
            log.append("claude")
            item = claude_queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item, 111

        def groq_call(client, messages, json_mode, status):
            log.append("groq json" if json_mode else "groq text")
            item = groq_json if json_mode else groq_text
            if item is None or isinstance(item, Exception):
                raise item or RuntimeError("Groq is down")
            return item, None, "groq-model"

        monkeypatch.setattr(agent, "_claude_call", claude_call)
        monkeypatch.setattr(agent, "_groq_call", groq_call)
        return log
    return install


def ask():
    return agent.format_answer("system", "user", {"CLM-1001"}, require_backing=True)


def test_claude_answers_first(llms):
    log = llms([GOOD])
    answer, tokens, model = ask()
    assert log == ["claude"] and model == agent.CLAUDE_MODEL and tokens == 111
    assert answer["risk_level"] == "high" and answer["likely_reasons"][0]["claim_ids"] == ["CLM-1001"]


def test_claude_gets_one_retry(llms):
    log = llms([RuntimeError("overloaded"), GOOD])
    assert ask()[2] == agent.CLAUDE_MODEL and log == ["claude", "claude"]


def test_an_answer_that_fails_the_checks_counts_as_a_failure(llms):
    log = llms([{"risk_level": "severe"}, GOOD])
    assert ask()[0]["risk_level"] == "high" and log == ["claude", "claude"]


def test_groq_json_mode_after_claude_fails_twice(llms):
    log = llms([RuntimeError("a"), RuntimeError("b")], groq_json=json.dumps(GOOD))
    answer, _, model = ask()
    assert log == ["claude", "claude", "groq json"] and model == "groq-model" and answer["risk_level"] == "high"


def test_groq_plain_text_after_json_mode_fails(llms):
    text = "Here is the review:\n" + json.dumps(GOOD) + "\nHope that helps."
    log = llms([RuntimeError("a"), RuntimeError("b")], groq_json="not json at all", groq_text=text)
    answer, _, model = ask()
    assert log == ["claude", "claude", "groq json", "groq text"]
    assert model == "groq-model" and answer["likely_reasons"][0]["reason"] == "Room rent above the cap"


def test_nothing_when_every_model_fails(llms):
    log = llms([RuntimeError("a"), RuntimeError("b")])
    assert ask() == (None, None, None)
    assert log == ["claude", "claude", "groq json", "groq text"]


def test_claude_is_skipped_without_a_key(llms, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    log = llms([GOOD], groq_json=json.dumps(GOOD))
    assert ask()[2] == "groq-model" and log == ["groq json"]


def test_review_falls_back_to_the_recalled_claims(llms, hindsight):
    hindsight(facts=past_denials(3))
    llms([RuntimeError("a"), RuntimeError("b")])
    notes = []
    result = agent.review_claim(make_claim(), status=notes.append)
    assert result["formatting_failed"] is True and result["model"] is None
    assert result["risk_level"] == "medium" and result["likely_reasons"] == []
    assert [c["claim_id"] for c in result["cited_claims"]] == ["CLM-1001", "CLM-1002", "CLM-1003"]
    assert result["cited_claims"][0]["outcome"] == "denied"
    assert notes[-1] == "Could not format the answer; showing the recalled claims instead"
    assert agent._load_predictions() == {}  # a failed review is not saved as a prediction


def test_cold_start_review_survives_the_general_check_failing(hindsight, answers):
    hindsight(facts=past_denials(2))
    answers(memory=raw_answer("high", [("Room rent above the cap", ["CLM-1001"])]), general=None)
    result = agent.review_claim(make_claim(), save=False)
    assert result["risk_level"] == "high" and not result.get("formatting_failed")
