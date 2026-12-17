"""Claim denial agent: review a claim against Hindsight memory before submission.

review_claim(claim, use_memory=True) -> dict
log_outcome(claim, outcome)          -> retains the result so the agent learns from it
insurer_summary(insurer)             -> cached "what we've learned about this insurer"
claims_learned()                     -> how many claims are in memory

Hindsight does the remembering and the reasoning (recall + reflect).
The LLM only formats the final answer as JSON: Claude first, Groq as the fallback.
"""

import inspect
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from groq import Groq
from hindsight_client import Hindsight

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

BANK_ID = "city-hospital"
# Claude writes the review. Set CLAUDE_MODEL in .env to use a different model.
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL") or "claude-haiku-5-5"
# Reserved for a later feature (longer written output). Not used anywhere yet.
CLAUDE_WRITER_MODEL = os.getenv("CLAUDE_WRITER_MODEL") or "claude-sonnet-5-5"
# Groq is the fallback when Claude is unavailable. Its free tier allows 100 requests a day per model, so fall back down this list when one runs out.
# Set GROQ_MODEL in .env to put a different model first.
MODELS = [m for m in dict.fromkeys([os.getenv("GROQ_MODEL"), "openai/gpt-oss-120b", "openai/gpt-oss-20b"]) if m]
_exhausted = set()  # models that hit their daily cap in this process
MAX_CITED_CLAIMS = 8
MAX_PROMPT_TOKENS = 2000
IST = timezone(timedelta(hours=5, minutes=30))
RISK_LEVELS = ("low", "medium", "high")
SUMMARY_CACHE_FILE = ROOT / ".cache" / "insurer_summaries.json"

OUTPUT_RULES = """Return one JSON object with exactly these keys:
- "risk_level": "high" if the claim is likely to be denied, or to take a proportionate deduction or any deduction of roughly 10%% of the claim or more; "medium" if it is likely to be paid in full or nearly so, but only after queries or delay; "low" if it is likely to be approved cleanly.
- "likely_reasons": list of {"reason": short string, "claim_ids": [...]}, why the insurer may deny, reduce or query it (empty if none). %s
- "fixes": list of short strings, what the billing desk should do before submitting.
- "missing_items": list of documents or facts missing from this claim (empty if none).
- "cited_claims": list of {"claim_id": "...", "reason": "one line on why this past claim is relevant"}.
A reason for a past denial applies to this claim only if this claim has the same gap. Check "Documents attached" and the claim's facts against what the past denied claims lacked. If this claim already has everything they lacked, it resembles the past approvals: do not list that reason, leave "missing_items" empty, and rate the risk on what remains.
Amounts are in Indian rupees. Be specific and brief."""

SYSTEM_WITH_MEMORY = (
    "You format a pre-submission review of a health insurance claim for an Indian hospital billing desk. "
    "You are given the new claim, reasoning drawn from the hospital's memory of past claims, and the past "
    "claims themselves. Base the answer only on that material; cite only claim IDs listed under PAST CLAIMS.\n\n"
    + OUTPUT_RULES % ('"claim_ids" lists the PAST CLAIMS that show this reason; a reason with no '
                      "backing past claim is discarded, so give only reasons the past claims support.")
)
SYSTEM_NO_MEMORY = (
    "You review a health insurance claim for an Indian hospital billing desk before it is submitted. "
    "You have no history of past claims with this insurer, so judge from the claim details and general "
    "knowledge only. \"cited_claims\" must be an empty list.\n\n"
    + OUTPUT_RULES % '"claim_ids" must be an empty list.'
)


# ---------------------------------------------------------------- helpers


def _rs(amount):
    return f"Rs {int(amount):,}"


def _say(status, message):
    if status:
        status(message)


def claim_summary(claim):
    """The claim as the desk sees it. Only whitelisted fields, so test labels never leak in."""
    lines = [
        f"Claim {claim['claim_id']}: {claim['claim_type']} claim to {claim['insurer']} (TPA: {claim['tpa']}).",
        f"Patient: {claim['patient_name']}, age {claim['patient_age']}. Policy: {claim['policy_type']}, "
        f"sum insured {_rs(claim['sum_insured'])}, started {claim['policy_start_date']} "
        f"({claim['policy_age_months']} months before admission).",
        f"Diagnosis: {claim['diagnosis']}. Procedure: {claim['procedure']}. Amount claimed: {_rs(claim['amount'])}.",
        f"Stay: {claim['length_of_stay_days']} day(s) in a {claim['room_category']} at "
        f"{_rs(claim['room_rent_per_day'])} per day.",
        f"Documents attached: {', '.join(claim['documents_attached'])}.",
    ]
    if claim.get("notes"):
        lines.append(f"Notes: {claim['notes']}")
    return "\n".join(lines)


def _hindsight():
    return Hindsight(
        base_url=os.getenv("HINDSIGHT_BASE_URL", "https://api.hindsight.ai"),
        api_key=os.environ["HINDSIGHT_API_KEY"],
    )


def claims_learned(bank_id=BANK_ID):
    """Number of claims retained in the bank (one document per claim)."""
    with _hindsight() as client:
        return client.list_documents(bank_id, limit=1).total


def recent_outcomes(insurer, limit=3, bank_id=BANK_ID):
    """The latest outcomes the desk logged for one insurer, newest first.

    Read straight from the bank's documents, so a new outcome shows up as soon as it is saved.
    Returns [{"claim_id", "outcome", "reason", "logged_at"}, ...].
    """
    with _hindsight() as client:
        page = client.list_documents(bank_id, tags=[insurer], tags_match="any_strict", limit=100)
    logged = []
    for doc in page.items:
        meta = (doc.retain_params or {}).get("metadata") or {}
        if meta.get("source") == "logged":
            logged.append({"claim_id": doc.id, "outcome": meta.get("outcome", ""),
                           "reason": meta.get("reason", ""), "logged_at": doc.updated_at or doc.created_at})
    logged.sort(key=lambda d: d["logged_at"] or "", reverse=True)
    return logged[:limit]


def delete_claims(claim_ids, bank_id=BANK_ID):
    """Delete claims from the bank by ID (used by reset_demo.py). Returns the IDs actually deleted."""
    wanted, deleted = set(claim_ids), []
    with _hindsight() as client:
        page = client.list_documents(bank_id, limit=500)
        for doc in page.items:
            if doc.id in wanted:
                call = client.documents.delete_document(bank_id, doc.id)
                if inspect.isawaitable(call):  # the low-level API is async; run it the way the client does
                    sys.modules[Hindsight.__module__]._run_async(call)
                deleted.append(doc.id)
    return sorted(deleted)


def clear_summary_cache():
    """Forget the cached insurer summaries, in memory and on disk."""
    global _summaries
    _summaries = None
    SUMMARY_CACHE_FILE.unlink(missing_ok=True)


def _clean(text):
    """Drop the '| When: ... | Involving: ...' tail Hindsight adds to fact text."""
    return text.split(" | ")[0].strip()


def _normalise_outcome(value):
    """Map any outcome wording to denied / partially approved / approved."""
    value = str(value or "").lower()
    if "partial" in value or "deduct" in value:
        return "partially approved"
    if "denied" in value or "denial" in value or "reject" in value:
        return "denied"
    if "approv" in value or "paid" in value:
        return "approved"
    return None


def _outcome_of(texts, metadata=None):
    """Mark a past claim: from the outcome stored at retain time, else from the wording of its facts."""
    stored = _normalise_outcome((metadata or {}).get("outcome"))
    if stored:
        return stored
    blob = " ".join(texts).lower()
    if re.search(r"\bdenied\b|\bdenial\b", blob):
        return "denied"
    if re.search(r"(?<!no )(?<!without )(?<!any )deduct|partially approved|proportionate", blob):
        return "partially approved"
    if re.search(r"\bapproved\b|paid in full|\bsettled\b", blob):
        return "approved"
    return None


OUTCOME_WORDS = re.compile(r"denied|denial|rejected|deduct|approved|overturned|query|queries|resubmit", re.I)


def group_past_claims(facts):
    """Group cited facts by claim ID, mark each, keep at most 8: denials first, then approvals as contrast."""
    by_claim, metadata = {}, {}
    for fact in facts:  # recall order = relevance order
        by_claim.setdefault(fact.document_id, []).append(_clean(fact.text))
        metadata.setdefault(fact.document_id, fact.metadata)

    claims = []
    for claim_id, texts in by_claim.items():
        outcome = _outcome_of(texts, metadata[claim_id])
        if outcome is None:
            continue  # only context facts came back; nothing to learn from
        # most useful snippet first: facts that state the outcome or the fix
        texts = sorted(texts, key=lambda t: 0 if OUTCOME_WORDS.search(t) else 1)
        claims.append({"claim_id": claim_id, "outcome": outcome, "facts": texts})

    problems = [c for c in claims if c["outcome"] != "approved"]
    problems.sort(key=lambda c: 0 if c["outcome"] == "denied" else 1)
    approvals = [c for c in claims if c["outcome"] == "approved"]
    contrast = min(len(approvals), 2)  # hold two slots for approvals when there are any
    kept = problems[:MAX_CITED_CLAIMS - contrast]
    return kept + approvals[:MAX_CITED_CLAIMS - len(kept)]


def _estimate_tokens(text):
    return int(len(text) / 3.3)  # deliberately conservative


def _build_memory_prompt(claim, reflect_text, past_claims, summary_text):
    """Assemble the Groq prompt and trim it until it fits under MAX_PROMPT_TOKENS."""
    fact_chars, reflect_chars, summary_chars = 280, 1500, 600
    while True:
        past = "\n".join(
            f"- {c['claim_id']} [{c['outcome']}]: {' '.join(c['facts'])[:fact_chars]}" for c in past_claims
        ) or "(none recalled)"
        user = (
            f"NEW CLAIM\n{claim_summary(claim)}\n\n"
            f"REASONING FROM MEMORY\n{reflect_text[:reflect_chars]}\n\n"
            f"PAST CLAIMS WITH THIS INSURER\n{past}\n\n"
            f"WHAT WE HAVE LEARNED ABOUT THIS INSURER\n{summary_text[:summary_chars] or '(nothing yet)'}"
        )
        if _estimate_tokens(SYSTEM_WITH_MEMORY + user) <= MAX_PROMPT_TOKENS or fact_chars <= 120:
            return user
        fact_chars, reflect_chars, summary_chars = fact_chars - 40, reflect_chars - 250, max(150, summary_chars - 150)


# ---------------------------------------------------------------- per-insurer summary (cached reflect)

_summaries = None  # {"bank|insurer": {"text": ..., "updated_at": ...}}
_summaries_stamp = None  # the cache file's modified time when we last read it


def _cache_stamp():
    try:
        return SUMMARY_CACHE_FILE.stat().st_mtime_ns
    except OSError:
        return None


def _load_summaries():
    """Load the cache, and reload it if the file changed or was deleted (e.g. by reset_demo.py)."""
    global _summaries, _summaries_stamp
    stamp = _cache_stamp()
    if _summaries is None or stamp != _summaries_stamp:
        try:
            _summaries = json.loads(SUMMARY_CACHE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _summaries = {}
        _summaries_stamp = stamp
    return _summaries


def insurer_summary(insurer, refresh=False, bank_id=BANK_ID):
    """What memory says about one insurer: denial patterns and fixes that worked.

    One reflect call per insurer, cached in memory and in .cache/ so restarts are instant.
    log_outcome refreshes it. Returns {"text", "updated_at"}.
    """
    cache = _load_summaries()
    key = f"{bank_id}|{insurer}"
    if refresh or key not in cache:
        with _hindsight() as client:
            reflected = client.reflect(
                bank_id=bank_id,
                query=(
                    f"Summarise what our past claims show about {insurer} for the billing desk. "
                    "Use short bullet points under three headings: 'Denial and deduction patterns', "
                    "'Fixes that worked', and 'What gets approved cleanly'. Name the claim IDs behind "
                    "each point. Keep it under 180 words."
                ),
                budget="low", tags=[insurer], tags_match="any_strict",
            )
        cache[key] = {"text": (reflected.text or "").strip(),
                      "updated_at": datetime.now(IST).isoformat(timespec="seconds")}
        try:
            SUMMARY_CACHE_FILE.parent.mkdir(exist_ok=True)
            SUMMARY_CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            global _summaries_stamp
            _summaries_stamp = _cache_stamp()
        except OSError:
            pass  # the in-memory copy is enough to keep going
    return cache[key]


# ---------------------------------------------------------------- LLM: formatting only (Claude, then Groq)


def _groq_call(client, messages, json_mode, status):
    """One Groq call. Waits out rate limits, telling the UI each time."""
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    for _ in range(6):
        model = next((m for m in MODELS if m not in _exhausted), None)
        if model is None:
            raise RuntimeError("every Groq model has hit its daily request limit")
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.2,
                max_completion_tokens=1200, reasoning_effort="low", **kwargs,
            )
            return response.choices[0].message.content or "", response.usage, model
        except Exception as exc:
            if getattr(exc, "status_code", None) not in (413, 429):
                raise
            headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
            try:
                wait = float(headers.get("retry-after", 20)) + 1
            except ValueError:
                wait = 20.0
            if wait > 30:  # a long wait means the daily cap, not the per-minute one: use the next model
                _exhausted.add(model)
                _say(status, f"Rate limited on {model}, retrying with the next model")
                continue
            _say(status, f"Rate limited, retrying in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("Groq is still rate limited after several waits")


def _check_answer(data, allowed_ids, require_backing):
    """Validate Groq's JSON. With memory on, a likely reason must be backed by a recalled claim."""
    if not isinstance(data, dict) or str(data.get("risk_level", "")).lower() not in RISK_LEVELS:
        raise ValueError("risk_level missing or not low/medium/high")
    answer = {"risk_level": data["risk_level"].lower()}

    reasons, dropped = [], []
    for item in data.get("likely_reasons") or []:
        if isinstance(item, dict):
            text = str(item.get("reason", "")).strip()
            ids = [i for i in item.get("claim_ids") or [] if i in allowed_ids]  # drop invented IDs
        else:
            text, ids = str(item).strip(), []
        if not text:
            continue
        if require_backing and not ids:
            dropped.append(text)  # not supported by any past claim from this insurer
        else:
            reasons.append({"reason": text, "claim_ids": ids})
    answer["likely_reasons"] = reasons
    answer["dropped_reasons"] = dropped

    for key in ("fixes", "missing_items"):
        value = data.get(key) or []
        if isinstance(value, str):
            value = [value]
        answer[key] = [str(v) for v in value]

    cited = []
    for item in data.get("cited_claims") or []:
        if isinstance(item, dict) and item.get("claim_id") in allowed_ids:
            cited.append({"claim_id": item["claim_id"], "reason": str(item.get("reason", ""))})
    listed = {c["claim_id"] for c in cited}
    for reason in reasons:  # every claim that backs a reason is shown as a citation
        for claim_id in reason["claim_ids"]:
            if claim_id not in listed:
                listed.add(claim_id)
                cited.append({"claim_id": claim_id, "reason": reason["reason"]})
    answer["cited_claims"] = cited
    return answer


# The same JSON shape OUTPUT_RULES describes, enforced by Claude's structured output.
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_level": {"type": "string", "enum": list(RISK_LEVELS)},
        "likely_reasons": {"type": "array", "items": {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "claim_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["reason", "claim_ids"], "additionalProperties": False}},
        "fixes": {"type": "array", "items": {"type": "string"}},
        "missing_items": {"type": "array", "items": {"type": "string"}},
        "cited_claims": {"type": "array", "items": {
            "type": "object",
            "properties": {"claim_id": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["claim_id", "reason"], "additionalProperties": False}},
    },
    "required": ["risk_level", "likely_reasons", "fixes", "missing_items", "cited_claims"],
    "additionalProperties": False,
}


def _claude_call(client, system, user):
    """One Claude call with structured output. Returns (parsed JSON, input tokens)."""
    response = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=8000, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": REVIEW_SCHEMA}},
    )
    if response.stop_reason != "end_turn":  # refusal or max_tokens: the JSON is absent or cut short
        raise ValueError(f"Claude stopped with {response.stop_reason}")
    text = next(block.text for block in response.content if block.type == "text")
    return json.loads(text), response.usage.input_tokens


def format_answer(system, user, allowed_ids, require_backing, status=None):
    """Claude, one retry, then Groq in JSON mode, then Groq plain text.

    Returns (answer or None, prompt_tokens, model that answered or None).
    """
    prompt_tokens = None
    if os.getenv("ANTHROPIC_API_KEY"):
        client = anthropic.Anthropic(timeout=60.0, max_retries=1)
        for label in ("first try", "retry"):
            try:
                data, prompt_tokens = _claude_call(client, system, user)
                return _check_answer(data, allowed_ids, require_backing), prompt_tokens, CLAUDE_MODEL
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                    anthropic.NotFoundError, anthropic.BadRequestError) as exc:
                # a bad key, model name or request will not succeed on a second try
                _say(status, f"Claude is not available ({type(exc).__name__}), using the backup model")
                break
            except anthropic.RateLimitError:
                _say(status, f"Rate limited on {CLAUDE_MODEL}" + (", retrying" if label == "first try"
                                                                 else ", retrying with the next model"))
            except Exception as exc:  # other API errors, connection errors, or JSON that fails our checks
                _say(status, f"Claude {label} failed ({type(exc).__name__}), "
                             + ("trying again" if label == "first try" else "using the backup model"))

    client = Groq(max_retries=0)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for label, json_mode in [("JSON mode", True), ("plain-text fallback", False)]:
        try:
            text, usage, model = _groq_call(client, messages, json_mode, status)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            if not json_mode:
                text = text[text.index("{"): text.rindex("}") + 1]
            return _check_answer(json.loads(text), allowed_ids, require_backing), prompt_tokens, model
        except Exception as exc:
            _say(status, f"Groq {label} failed ({type(exc).__name__}), trying again")
    return None, prompt_tokens, None


# ---------------------------------------------------------------- public API


def review_claim(claim, use_memory=True, status=None):
    """Review a claim before submission.

    status: optional callable(str) the UI can pass to show progress, e.g. "Rate limited, retrying in 12s".
    Returns risk_level, likely_reasons, fixes, missing_items, cited_claims, plus the evidence behind them.
    """
    started = time.perf_counter()
    result = {"claim_id": claim["claim_id"], "insurer": claim["insurer"], "used_memory": use_memory,
              "insurer_summary": None, "past_claims": [], "reasoning": "", "timings": {}}

    if not use_memory:
        _say(status, "Writing the report (no memory used)")
        answer, tokens, model = format_answer(SYSTEM_NO_MEMORY, f"NEW CLAIM\n{claim_summary(claim)}", set(),
                                              require_backing=False, status=status)
    else:
        insurer = claim["insurer"]
        query = (
            f"{claim['claim_type']} claim for {claim['procedure']} ({claim['diagnosis']}), "
            f"{claim['room_category']} at {_rs(claim['room_rent_per_day'])} per day, "
            f"policy {claim['policy_age_months']} months old: past denials, deductions, queries and approvals"
        )
        with _hindsight() as client:
            _say(status, f"Recalling past claims with {insurer}")
            t0 = time.perf_counter()
            recalled = client.recall(bank_id=BANK_ID, query=query, budget="mid",
                                     tags=[insurer], tags_match="any_strict")
            result["timings"]["recall_s"] = round(time.perf_counter() - t0, 1)
            # observations carry no document_id, so only world and experience facts can be cited
            # ... and never the claim under review itself, if its outcome was logged earlier
            facts = [r for r in recalled.results if r.type in ("world", "experience")
                     and r.document_id and r.document_id != claim["claim_id"]]
            result["past_claims"] = group_past_claims(facts)

            _say(status, f"Reasoning over {len(result['past_claims'])} past claims")
            t0 = time.perf_counter()
            reflected = client.reflect(
                bank_id=BANK_ID,
                query=(
                    f"A new claim is about to be submitted to {insurer}.\n{claim_summary(claim)}\n\n"
                    "Based on past claims with this insurer: is it likely to be approved cleanly, queried, "
                    "reduced or denied, and why? What is missing from it, and which fixes worked before? "
                    "A past denial reason applies only if this claim has the same gap: compare its documents "
                    "and facts with what the denied claims lacked and with what the approved claims had. "
                    "If it already has everything, say it should be approved. Name the past claim IDs you rely on. "
                    f"Rely only on other claims: ignore any earlier record of {claim['claim_id']} itself."
                ),
                budget="low", tags=[insurer], tags_match="any_strict",
            )
            result["reasoning"] = reflected.text or ""
            result["timings"]["reflect_s"] = round(time.perf_counter() - t0, 1)

        t0 = time.perf_counter()
        result["insurer_summary"] = insurer_summary(insurer)  # cached after the first call per insurer
        result["timings"]["summary_s"] = round(time.perf_counter() - t0, 1)

        _say(status, "Writing the report")
        user = _build_memory_prompt(claim, result["reasoning"], result["past_claims"],
                                    result["insurer_summary"]["text"])
        allowed = {c["claim_id"] for c in result["past_claims"]}
        answer, tokens, model = format_answer(SYSTEM_WITH_MEMORY, user, allowed, require_backing=True, status=status)

    if answer is None:  # Claude and Groq both failed: still give the desk something usable
        answer = {"risk_level": "medium", "likely_reasons": [], "dropped_reasons": [], "fixes": [],
                  "missing_items": [],
                  "cited_claims": [{"claim_id": c["claim_id"], "reason": c["facts"][0][:160]}
                                   for c in result["past_claims"]]}
        result["formatting_failed"] = True
        _say(status, "Could not format the answer; showing the recalled claims instead")

    outcomes = {c["claim_id"]: c["outcome"] for c in result["past_claims"]}
    for cited in answer["cited_claims"]:
        cited["outcome"] = outcomes.get(cited["claim_id"])
    result.update(answer)
    result["model"] = model  # which model wrote the report; None if formatting failed
    result["groq_prompt_tokens"] = tokens  # prompt tokens of whichever model answered (name kept for app.py)
    result["timings"]["total_s"] = round(time.perf_counter() - started, 1)
    return result


def log_outcome(claim, outcome, bank_id=BANK_ID, refresh_summary=True):
    """Retain what happened to a claim so future reviews can cite it, then refresh that insurer's summary.

    outcome: a string, or a dict with outcome / denial_reason / fix_applied / final_result.
    """
    if isinstance(outcome, str):
        outcome = {"outcome": outcome}
    parts = [claim_summary(claim), f"Outcome: {outcome['outcome']}."]
    if outcome.get("denial_reason"):
        parts.append(f"Reason given by the insurer: {outcome['denial_reason']}")
    if outcome.get("fix_applied"):
        parts.append(f"Fix applied by the billing desk: {outcome['fix_applied']}")
    if outcome.get("final_result"):
        parts.append(f"Final result: {outcome['final_result']}")
    # metadata comes back with recalled facts and document listings; "source" marks desk-logged outcomes
    metadata = {"claim_id": claim["claim_id"], "outcome": str(outcome["outcome"]), "source": "logged"}
    if outcome.get("denial_reason"):
        metadata["reason"] = str(outcome["denial_reason"])[:300]
    with _hindsight() as client:
        response = client.retain(
            bank_id=bank_id,
            content="\n".join(parts),
            context="insurance claim outcome logged by the billing desk",
            document_id=claim["claim_id"],
            timestamp=datetime.now(IST).isoformat(timespec="seconds"),
            tags=[claim["insurer"]],
            metadata=metadata,
        )
    result = {"success": response.success, "claim_id": claim["claim_id"], "bank_id": bank_id}
    if refresh_summary:
        result["insurer_summary"] = insurer_summary(claim["insurer"], refresh=True, bank_id=bank_id)
    return result
