"""Claim denial agent: review a claim against Hindsight memory before submission.

review_claim(claim, use_memory=True) -> dict
log_outcome(claim, outcome)          -> retains the result so the agent learns from it

Hindsight does the remembering and the reasoning (recall + reflect).
Groq only formats the final answer as JSON.
"""

import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from hindsight_client import Hindsight

load_dotenv(Path(__file__).parent / ".env")

BANK_ID = "city-hospital"
MODEL = "openai/gpt-oss-120b"
MAX_CITED_CLAIMS = 8
MAX_PROMPT_TOKENS = 2000
IST = timezone(timedelta(hours=5, minutes=30))
RISK_LEVELS = ("low", "medium", "high")

OUTPUT_RULES = """Return one JSON object with exactly these keys:
- "risk_level": "high" if the claim is likely to be denied, or to take a proportionate deduction or any deduction of roughly 10% of the claim or more; "medium" if it is likely to be paid in full or nearly so, but only after queries or delay; "low" if it is likely to be approved cleanly.
- "likely_reasons": list of short strings, why the insurer may deny, reduce or query it (empty if none).
- "fixes": list of short strings, what the billing desk should do before submitting.
- "missing_items": list of documents or facts missing from this claim (empty if none).
- "cited_claims": list of {"claim_id": "...", "reason": "one line on why this past claim is relevant"}.
A reason for a past denial applies to this claim only if this claim has the same gap. Check "Documents attached" and the claim's facts against what the past denied claims lacked. If this claim already has everything they lacked, it resembles the past approvals: do not list that reason, leave "missing_items" empty, and rate the risk on what remains.
Amounts are in Indian rupees. Be specific and brief."""

SYSTEM_WITH_MEMORY = (
    "You format a pre-submission review of a health insurance claim for an Indian hospital billing desk. "
    "You are given the new claim, reasoning drawn from the hospital's memory of past claims, and the past "
    "claims themselves. Base the answer only on that material; cite only claim IDs listed under PAST CLAIMS.\n\n"
    + OUTPUT_RULES
)
SYSTEM_NO_MEMORY = (
    "You review a health insurance claim for an Indian hospital billing desk before it is submitted. "
    "You have no history of past claims with this insurer, so judge from the claim details and general "
    "knowledge only. \"cited_claims\" must be an empty list.\n\n" + OUTPUT_RULES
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


def _build_memory_prompt(claim, reflect_text, past_claims, insights):
    """Assemble the Groq prompt and trim it until it fits under MAX_PROMPT_TOKENS."""
    fact_chars, reflect_chars, insight_count = 280, 1500, 4
    while True:
        past = "\n".join(
            f"- {c['claim_id']} [{c['outcome']}]: {' '.join(c['facts'])[:fact_chars]}" for c in past_claims
        ) or "(none recalled)"
        notes = "\n".join(f"- {i[:200]}" for i in insights[:insight_count]) or "(none)"
        user = (
            f"NEW CLAIM\n{claim_summary(claim)}\n\n"
            f"REASONING FROM MEMORY\n{reflect_text[:reflect_chars]}\n\n"
            f"PAST CLAIMS WITH THIS INSURER\n{past}\n\n"
            f"INSURER INSIGHTS\n{notes}"
        )
        if _estimate_tokens(SYSTEM_WITH_MEMORY + user) <= MAX_PROMPT_TOKENS or fact_chars <= 120:
            return user
        fact_chars, reflect_chars, insight_count = fact_chars - 40, reflect_chars - 250, max(1, insight_count - 1)


# ---------------------------------------------------------------- Groq: formatting only


def _groq_call(client, messages, json_mode, status):
    """One Groq call. Waits out rate limits, telling the UI each time."""
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    for _ in range(5):
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0.2,
                max_completion_tokens=1200, reasoning_effort="low", **kwargs,
            )
            return response.choices[0].message.content or "", response.usage
        except Exception as exc:
            if getattr(exc, "status_code", None) not in (413, 429):
                raise
            headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
            try:
                wait = min(60.0, float(headers.get("retry-after", 20)) + 1)
            except ValueError:
                wait = 20.0
            _say(status, f"rate limited, retrying in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("Groq is still rate limited after several waits")


def _check_answer(data, allowed_ids):
    if not isinstance(data, dict) or str(data.get("risk_level", "")).lower() not in RISK_LEVELS:
        raise ValueError("risk_level missing or not low/medium/high")
    answer = {"risk_level": data["risk_level"].lower()}
    for key in ("likely_reasons", "fixes", "missing_items"):
        value = data.get(key) or []
        if isinstance(value, str):
            value = [value]
        answer[key] = [str(v) for v in value]
    cited = []
    for item in data.get("cited_claims") or []:
        if isinstance(item, dict) and item.get("claim_id") in allowed_ids:  # drop invented IDs
            cited.append({"claim_id": item["claim_id"], "reason": str(item.get("reason", ""))})
    answer["cited_claims"] = cited
    return answer


def format_with_groq(system, user, allowed_ids, status=None):
    """JSON mode, one retry, then a plain-text fallback. Returns (answer or None, prompt_tokens)."""
    client = Groq(max_retries=0)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt_tokens = None
    for label, json_mode in [("JSON mode", True), ("JSON mode retry", True), ("plain-text fallback", False)]:
        try:
            text, usage = _groq_call(client, messages, json_mode, status)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            if not json_mode:
                text = text[text.index("{"): text.rindex("}") + 1]
            return _check_answer(json.loads(text), allowed_ids), prompt_tokens
        except Exception as exc:
            _say(status, f"Groq {label} failed ({type(exc).__name__}), trying again")
    return None, prompt_tokens


# ---------------------------------------------------------------- public API


def review_claim(claim, use_memory=True, status=None):
    """Review a claim before submission.

    status: optional callable(str) the UI can pass to show progress, e.g. "rate limited, retrying in 12s".
    Returns risk_level, likely_reasons, fixes, missing_items, cited_claims, plus the evidence behind them.
    """
    started = time.perf_counter()
    result = {"claim_id": claim["claim_id"], "used_memory": use_memory, "insurer_insights": [],
              "past_claims": [], "reasoning": "", "timings": {}}

    if not use_memory:
        _say(status, "Asking Groq without memory")
        answer, tokens = format_with_groq(SYSTEM_NO_MEMORY, f"NEW CLAIM\n{claim_summary(claim)}", set(), status)
    else:
        insurer = claim["insurer"]
        query = (
            f"{claim['claim_type']} claim for {claim['procedure']} ({claim['diagnosis']}), "
            f"{claim['room_category']} at {_rs(claim['room_rent_per_day'])} per day, "
            f"policy {claim['policy_age_months']} months old: past denials, deductions, queries and approvals"
        )
        with _hindsight() as client:
            _say(status, f"Recalling past {insurer} claims")
            t0 = time.perf_counter()
            recalled = client.recall(bank_id=BANK_ID, query=query, budget="mid",
                                     tags=[insurer], tags_match="any_strict")
            result["timings"]["recall_s"] = round(time.perf_counter() - t0, 1)

            facts = [r for r in recalled.results if r.type in ("world", "experience") and r.document_id]
            seen = set()
            for r in recalled.results:
                text = _clean(r.text)
                # observations that restate a single claim add nothing; keep cross-claim ones
                if r.type == "observation" and text not in seen and not text.startswith("Claim CLM-"):
                    seen.add(text)
                    result["insurer_insights"].append(text)
            result["past_claims"] = group_past_claims(facts)

            _say(status, "Reasoning over memory")
            t0 = time.perf_counter()
            reflected = client.reflect(
                bank_id=BANK_ID,
                query=(
                    f"A new claim is about to be submitted to {insurer}.\n{claim_summary(claim)}\n\n"
                    "Based on past claims with this insurer: is it likely to be approved cleanly, queried, "
                    "reduced or denied, and why? What is missing from it, and which fixes worked before? "
                    "A past denial reason applies only if this claim has the same gap: compare its documents "
                    "and facts with what the denied claims lacked and with what the approved claims had. "
                    "If it already has everything, say it should be approved. Name the past claim IDs you rely on."
                ),
                budget="low", tags=[insurer], tags_match="any_strict",
            )
            result["reasoning"] = reflected.text or ""
            result["timings"]["reflect_s"] = round(time.perf_counter() - t0, 1)

        _say(status, "Formatting the answer")
        user = _build_memory_prompt(claim, result["reasoning"], result["past_claims"], result["insurer_insights"])
        allowed = {c["claim_id"] for c in result["past_claims"]}
        answer, tokens = format_with_groq(SYSTEM_WITH_MEMORY, user, allowed, status)

    if answer is None:  # Groq failed three times: still give the desk something usable
        answer = {"risk_level": "medium", "likely_reasons": [], "fixes": [], "missing_items": [],
                  "cited_claims": [{"claim_id": c["claim_id"], "reason": c["facts"][0][:160]}
                                   for c in result["past_claims"]]}
        result["formatting_failed"] = True
        _say(status, "Could not format the answer; showing the raw reasoning instead")

    result.update(answer)
    result["groq_prompt_tokens"] = tokens
    result["timings"]["total_s"] = round(time.perf_counter() - started, 1)
    return result


def log_outcome(claim, outcome, bank_id=BANK_ID):
    """Retain what happened to a claim so future reviews can cite it.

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
    with _hindsight() as client:
        response = client.retain(
            bank_id=bank_id,
            content="\n".join(parts),
            context="insurance claim outcome logged by the billing desk",
            document_id=claim["claim_id"],
            timestamp=datetime.now(IST).isoformat(timespec="seconds"),
            tags=[claim["insurer"]],
            metadata={"claim_id": claim["claim_id"], "outcome": str(outcome["outcome"])},
        )
    return {"success": response.success, "claim_id": claim["claim_id"], "bank_id": bank_id}
