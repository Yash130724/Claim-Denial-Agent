"""Shared fixtures. Nothing here or in the tests touches the network: Hindsight, Claude and Groq are faked."""

import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent  # noqa: E402
import worklist  # noqa: E402

INSURER = "Dhruvtara Health Insurance"


def make_claim(**changes):
    claim = {
        "claim_id": "CLM-9001", "patient_name": "Asha Verma", "patient_age": 61, "insurer": INSURER,
        "tpa": "ClaimSaathi TPA", "claim_type": "Cashless pre-authorisation", "policy_type": "Individual health policy",
        "policy_start_date": "2024-01-10", "admission_date": "2026-12-11", "policy_age_months": 35,
        "sum_insured": 750000, "diagnosis": "Complete heart block",
        "procedure": "Permanent pacemaker implantation (dual chamber)", "amount": 226350,
        "length_of_stay_days": 3, "room_category": "Twin-sharing room", "room_rent_per_day": 4500,
        "documents_attached": ["Pre-authorisation request form", "Discharge summary", "Holter and ECG report",
                               "Pacemaker invoice with sticker", "Cardiologist's indication note"],
        "notes": "",
    }
    claim.update(changes)
    return claim


def fact(document_id, text, outcome=None, procedure=None, type="world", **metadata):
    meta = dict(metadata)
    if outcome:
        meta["outcome"] = outcome
    if procedure:
        meta["procedure"] = procedure
    return SimpleNamespace(text=text, type=type, document_id=document_id, metadata=meta, tags=[])


class FakeHindsight:
    """Stands in for hindsight_client.Hindsight. Records every call."""

    def __init__(self, facts=(), lesson_facts=(), documents=(), reflect_text="Reasoning from memory."):
        self.facts, self.lesson_facts = list(facts), list(lesson_facts)
        self.docs = list(documents)  # (document id, tags)
        self.reflect_text = reflect_text
        self.recalls, self.reflects, self.retained, self.deleted = [], [], [], []
        self.documents = SimpleNamespace(delete_document=self._delete)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def recall(self, bank_id, query, budget="mid", tags=None, tags_match="any"):
        self.recalls.append({"bank_id": bank_id, "tags": tags, "tags_match": tags_match})
        lessons_only = agent.LESSON_TAG in (tags or []) and tags_match == "all_strict"
        return SimpleNamespace(results=list(self.lesson_facts if lessons_only else self.facts))

    def reflect(self, bank_id, query, budget="low", tags=None, tags_match="any"):
        self.reflects.append(query)
        return SimpleNamespace(text=self.reflect_text)

    def retain(self, **kwargs):
        self.retained.append(kwargs)
        return SimpleNamespace(success=True)

    def list_documents(self, bank_id, tags=None, tags_match="any", limit=100, offset=0):
        docs = [d for d in self.docs if not tags or set(tags) & set(d[1])]
        items = [SimpleNamespace(id=d[0], retain_params={}, updated_at=None, created_at=None) for d in docs]
        return SimpleNamespace(items=items[offset:offset + limit], total=len(items))

    def _delete(self, bank_id, document_id):
        self.docs = [d for d in self.docs if d[0] != document_id]
        self.deleted.append(document_id)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """No network, no real keys, and every file the agent writes goes to a temporary folder."""
    def no_network(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"a test tried to open a network connection to {host}")
        return real_connect(self, address, *args, **kwargs)

    real_connect = socket.socket.connect
    monkeypatch.setattr(socket.socket, "connect", no_network)

    def no_hindsight():
        raise AssertionError("a test reached the real Hindsight client; use the hindsight fixture")

    monkeypatch.setattr(agent, "_hindsight", no_hindsight)
    monkeypatch.setattr(agent, "PREDICTIONS_FILE", tmp_path / "predictions.json")
    monkeypatch.setattr(agent, "SUMMARY_CACHE_FILE", tmp_path / ".cache" / "insurer_summaries.json")
    monkeypatch.setattr(agent, "_summaries", None)
    monkeypatch.setattr(worklist, "CACHE_FILE", tmp_path / "worklist_cache.json")
    monkeypatch.setattr(agent, "_register_cache", {})
    monkeypatch.setattr(agent, "_exhausted", set())
    monkeypatch.setattr(agent.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


@pytest.fixture
def hindsight(monkeypatch):
    """Install a FakeHindsight. Call it with facts / lesson_facts / documents; returns the fake."""
    def install(**kwargs):
        fake = FakeHindsight(**kwargs)
        monkeypatch.setattr(agent, "_hindsight", lambda: fake)
        monkeypatch.setattr(agent, "insurer_summary", lambda insurer, refresh=False, bank_id=None:
                            {"text": "", "updated_at": None})
        return fake
    return install


@pytest.fixture
def answers(monkeypatch):
    """Replace format_answer. Give the raw JSON each prompt should 'return'; the real checks still run."""
    def install(memory=None, general=None):
        calls = []

        def fake(system, user, allowed_ids, require_backing, status=None):
            kind = "general" if system is agent.SYSTEM_NO_MEMORY else "memory"
            calls.append({"kind": kind, "require_backing": require_backing, "allowed": set(allowed_ids)})
            raw = general if kind == "general" else memory
            if raw is None:
                return None, None, None
            return agent._check_answer(raw, allowed_ids, require_backing), 100, "fake-model"

        monkeypatch.setattr(agent, "format_answer", fake)
        return calls
    return install


def raw_answer(risk="low", reasons=(), missing=(), cited=(), fixes=()):
    return {"risk_level": risk, "likely_reasons": [{"reason": r, "claim_ids": list(ids)} for r, ids in reasons],
            "fixes": list(fixes), "missing_items": list(missing),
            "cited_claims": [{"claim_id": c, "reason": "relevant"} for c in cited]}


def past_denials(n=3, procedure="Permanent pacemaker implantation", start=1001):
    """n recalled past claims, the first two denied and the rest approved."""
    out = []
    for i in range(n):
        if i < 2:
            out.append(fact(f"CLM-{start + i}", "The claim was denied over room rent above the cap.", "Denied", procedure))
        else:
            out.append(fact(f"CLM-{start + i}", "The claim was approved in full.", "Approved", procedure))
    return out
