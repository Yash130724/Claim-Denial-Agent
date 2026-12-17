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
COLD_START_BELOW = 3  # fewer recalled past claims than this for the insurer: the cold start rule applies
GENERAL_LABEL = "General check, no history with this insurer yet"
MAX_PROMPT_TOKENS = 2000
IST = timezone(timedelta(hours=5, minutes=30))
RISK_LEVELS = ("low", "medium", "high")
SUMMARY_CACHE_FILE = ROOT / ".cache" / "insurer_summaries.json"
PREDICTIONS_FILE = ROOT / "data" / "predictions.json"  # what each review predicted, by claim ID
LESSON_TAG = "lesson"      # every lesson is tagged with its insurer and with this
LESSON_PREFIX = "LESSON-"  # a lesson's document ID is LESSON-<claim ID>
APPEAL_TAG = "appeal"      # every logged appeal result is tagged with its insurer and with this
APPEAL_PREFIX = "APPEAL-"  # an appeal result's document ID is APPEAL-<claim ID>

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


def rupees_indian(amount):
    """Rs 2,26,350: Indian digit grouping (last three digits, then pairs)."""
    digits = str(abs(int(amount)))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ("-" if int(amount) < 0 else "") + "Rs " + ",".join(groups + [tail])


def _say(status, message):
    if status:
        status(message)


def claim_summary(claim, _rs=_rs):
    """The claim as the desk sees it. Only whitelisted fields, so test labels never leak in.

    _rs formats rupee amounts; the letter writer passes rupees_indian, reviews keep the default.
    """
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
    """Number of claims retained in the bank (one document per claim). Lessons and appeal results are not counted."""
    with _hindsight() as client:
        total = client.list_documents(bank_id, limit=1).total
        extras = client.list_documents(bank_id, tags=[LESSON_TAG, APPEAL_TAG], tags_match="any_strict", limit=1).total
    return total - extras  # lessons and appeal results are not claims


def bank_documents(bank_id=BANK_ID):
    """Every document in the bank: claims plus lessons."""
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


def delete_claims(claim_ids, bank_id=BANK_ID, lessons=False):
    """Delete claims from the bank by ID (used by reset_demo.py). Returns the IDs actually deleted.

    lessons=True also deletes every lesson and appeal-result document (IDs starting with LESSON- or APPEAL-).
    """
    wanted, deleted = set(claim_ids), []
    with _hindsight() as client:
        page = client.list_documents(bank_id, limit=500)
        for doc in page.items:
            if doc.id in wanted or (lessons and doc.id.startswith((LESSON_PREFIX, APPEAL_PREFIX))):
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
        claims.append({"claim_id": claim_id, "outcome": outcome, "facts": texts,
                       "procedure": (metadata[claim_id] or {}).get("procedure") or _register().get(claim_id)})

    problems = [c for c in claims if c["outcome"] != "approved"]
    problems.sort(key=lambda c: 0 if c["outcome"] == "denied" else 1)
    approvals = [c for c in claims if c["outcome"] == "approved"]
    contrast = min(len(approvals), 2)  # hold two slots for approvals when there are any
    kept = problems[:MAX_CITED_CLAIMS - contrast]
    return kept + approvals[:MAX_CITED_CLAIMS - len(kept)]


# ---------------------------------------------------------------- document check (in code, no LLM)

# Documents the check can recognise: (name shown to the desk, pattern, only needed on cashless claims).
DOCUMENTS = [
    ("Coronary angiogram report and CD", r"angiogram|angiograph", False),
    ("2D echo report", r"2d[\s-]*echo|echocardiogra", False),
    ("ECG report", r"\becgs?\b|electrocardiogra", False),
    ("Holter report", r"holter", False),
    ("Cardiologist's indication note", r"cardiologist.{0,4}s? (indication )?note|indication note", False),
    ("Stent invoice with sticker", r"stent (invoice|sticker)|(invoice|sticker) (for|of) the stent", False),
    ("Pacemaker invoice with sticker", r"pacemaker (invoice|sticker)", False),
    ("Valve invoice with sticker", r"valve (invoice|sticker)", False),
    ("Implant invoice and sticker", r"implant.{0,30}(invoice|sticker)|(invoice|sticker).{0,30}implant", False),
    ("Discharge summary", r"discharge summary", False),
    ("Indoor case papers", r"case papers", False),
    ("KYC documents and cancelled cheque", r"\bkyc\b|cancelled cheque", False),
    ("Pre-authorisation request", r"pre-?\s?authori[sz]ation (request|form)", True),
]
DOCUMENTS = [(label, re.compile(pattern, re.I), cashless_only) for label, pattern, cashless_only in DOCUMENTS]
# A fact counts as a denial reason only if it talks about something missing or about the denial itself.
GAP_WORDS = re.compile(r"missing|absen|without|lack|fail|not (been )?(attached|provided|submitted|obtained|produced|"
                       r"included)|denied|denial|reject|resubmit|re-fil", re.I)
PREAUTH = re.compile(r"pre-?\s?authori[sz]", re.I)
# Procedures that need the same documents are one type; anything else is its own type.
PROCEDURE_TYPES = [
    ("angioplasty", r"angioplast"), ("bypass surgery", r"bypass|\bcabg\b"), ("pacemaker implantation", r"pacemaker"),
    ("valve replacement", r"valve"), ("joint replacement", r"(knee|hip|joint) replacement|arthroplast"),
]
# Related procedure types. A lesson learned on one type applies to the others in its group.
PROCEDURE_GROUPS = [
    ("cardiac", r"angioplast|bypass|\bcabg\b|pacemaker|valve|cardiac|cardio|coronary|heart|defibrillator|\bicd\b"),
    ("joint replacement", r"(knee|hip|joint) replacement|arthroplast"),
]
_register_cache = None


def _register():
    """Procedure of each seeded past claim, from the hospital's own claim file.

    Used only when a recalled fact carries no "procedure" in its metadata (claims seeded before that was stored).
    """
    global _register_cache
    if _register_cache is None:
        try:
            rows = json.loads((ROOT / "data" / "claims.json").read_text(encoding="utf-8"))
            _register_cache = {row["claim_id"]: row["procedure"] for row in rows}
        except (OSError, ValueError, KeyError):
            _register_cache = {}
    return _register_cache


def procedure_type(text):
    text = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    for name, pattern in PROCEDURE_TYPES:
        if re.search(pattern, text):
            return name
    return text or None


def procedure_group(text):
    """The group of related procedure types a procedure belongs to; its own type if it has no group."""
    for name, pattern in PROCEDURE_GROUPS:
        if re.search(pattern, str(text or ""), re.I):
            return name
    return procedure_type(text)


def documents_named(text):
    """Names of the known documents a piece of text mentions."""
    return [label for label, pattern, _ in DOCUMENTS if pattern.search(text or "")]


def is_reimbursement(claim):
    return "reimburse" in str(claim.get("claim_type", "")).lower()


def check_documents(claim, past_claims, lessons=()):
    """Documents that past denials or lessons say this insurer wants, and this claim does not have.

    past_claims are the recalled claims (already limited to this insurer by the recall tag filter): a
    denial counts only for the same procedure type. lessons are the recalled lessons for this insurer:
    a lesson naming a document counts for every related procedure type (the same procedure group).
    Returns [{"document": name, "claim_ids": [past claims denied over it], "lesson_ids": [claims the lessons are from]}].
    """
    wanted_type = procedure_type(claim.get("procedure"))
    attached = set(documents_named(" ; ".join(claim.get("documents_attached") or [])))
    cashless_only = {label for label, _, only in DOCUMENTS if only}
    found = {}

    def add(label, key, claim_id):
        if label in attached or (label in cashless_only and is_reimbursement(claim)):
            return
        ids = found.setdefault(label, {"claim_ids": [], "lesson_ids": []})[key]
        if claim_id not in ids:
            ids.append(claim_id)

    for past in past_claims:
        if past["outcome"] not in ("denied", "partially approved"):
            continue
        past_type = procedure_type(past.get("procedure")) if past.get("procedure") else next(
            (name for name, pattern in PROCEDURE_TYPES if re.search(pattern, " ".join(past["facts"]), re.I)), None)
        if past_type != wanted_type:
            continue
        for fact in past["facts"]:
            if GAP_WORDS.search(fact):
                for label in documents_named(fact):
                    add(label, "claim_ids", past["claim_id"])

    wanted_group = procedure_group(claim.get("procedure"))
    for lesson in lessons:
        if lesson.get("procedure_group") == wanted_group or lesson.get("procedure_type") == wanted_type:
            for label in lesson.get("documents") or []:
                add(label, "lesson_ids", lesson["claim_id"])
    return [{"document": label, **ids} for label, ids in found.items()]


def apply_document_check(claim, past_claims, answer, lessons=()):
    """Fold the document check into the model's answer. Returns the list from check_documents.

    Missing documents go first under missing_items, each gets a likely reason and citations, and the risk
    level becomes high: a document this insurer has denied claims over is missing. A reason that rests on
    a lesson carries "lesson_ids", which the page shows as "Lesson from CLM-X".
    """
    missing = check_documents(claim, past_claims, lessons)
    if not missing:
        return missing
    recalled = {p["claim_id"] for p in past_claims}
    labels = [m["document"] for m in missing]
    # keep the model's other missing items, minus ones that repeat a document found here
    others = [item for item in answer["missing_items"] if not set(documents_named(item)) & set(labels)]
    answer["missing_items"] = labels + others
    for m in missing:
        # the claim a lesson came from is itself a past denial: cite it when it was recalled
        m["claim_ids"] += [i for i in m["lesson_ids"] if i in recalled and i not in m["claim_ids"]]
        about = [r for r in answer["likely_reasons"] if m["document"] in documents_named(r["reason"])]
        if not about:
            why = (f"a lesson from {', '.join(m['lesson_ids'])} says to check for it" if m["lesson_ids"]
                   else f"{claim['insurer']} has denied past claims without it")
            about = [{"reason": f"{m['document']} is not attached; {why}", "claim_ids": list(m["claim_ids"])}]
            answer["likely_reasons"].insert(0, about[0])
        for reason in about:
            if m["lesson_ids"]:
                reason["lesson_ids"] = sorted(set(reason.get("lesson_ids", [])) | set(m["lesson_ids"]))
        listed = {c["claim_id"] for c in answer["cited_claims"]}
        for claim_id in m["claim_ids"]:
            if claim_id not in listed:
                answer["cited_claims"].append({"claim_id": claim_id,
                                               "reason": f"Denied when the {m['document']} was missing"})
    if answer["risk_level"] != "high":
        answer["risk_raised_from"] = answer["risk_level"]
        answer["risk_level"] = "high"
    return missing


# ---------------------------------------------------------------- predictions and lessons


def _load_predictions():
    try:
        return json.loads(PREDICTIONS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_predictions(entries):
    PREDICTIONS_FILE.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def save_prediction(claim, result):
    """Record what a review predicted, by claim ID. A later review of the same claim replaces it."""
    entries = _load_predictions()
    reasons = result.get("likely_reasons") or []
    entries[claim["claim_id"]] = {
        "claim_id": claim["claim_id"], "insurer": claim["insurer"], "procedure": claim.get("procedure", ""),
        "prediction": {
            "risk_level": result["risk_level"],
            "primary_reason": reasons[0]["reason"] if reasons else None,
            "missing_items": list(result.get("missing_items") or []),
            "cited_claims": [c["claim_id"] for c in result.get("cited_claims") or []],
            "model": result.get("model"), "used_memory": result.get("used_memory"),
            "predicted_at": datetime.now(IST).isoformat(timespec="seconds"),
        },
    }  # an outcome logged for an earlier prediction is dropped: it no longer matches this one
    _save_predictions(entries)


def expected_risk(outcome):
    """The risk level an outcome corresponds to, by the same definitions the review uses."""
    value = str(outcome or "").lower()
    if "query" in value:
        return "medium"
    if any(word in value for word in ("partial", "deduct", "denied", "denial", "reject")):
        return "high"
    if "approv" in value or "paid" in value:
        return "low"
    return None


# The reason-matching rule of eval_v2.py (fixed before that evaluation ran; see its docstring).
CATEGORY_PATTERNS = [  # checked in this order
    ("room_rent", r"room rent|room category|room rate|room charge|proportionate"),
    ("waiting_period", r"waiting period|pre-?existing|\bPED\b"),
    ("insurer_query", r"\bquer(y|ies|ied)\b|clarification|delay|slow|\bhold|asks for|requests"),
]


def reason_category(text):
    for name, pattern in CATEGORY_PATTERNS:
        if re.search(pattern, text, re.I):
            return name
    if documents_named(text) or re.search(r"missing|not attached", text, re.I):
        return "missing_document"
    return "other"


def primary_category(result):
    reasons = result["likely_reasons"]
    return reason_category(reasons[0]["reason"]) if reasons else "none"


def reason_correct(result, expected_reason):
    reasons = result["likely_reasons"]
    if expected_reason == "none":
        return not reasons
    if expected_reason.startswith("missing_document:"):
        wanted = set(documents_named(expected_reason.split(":", 1)[1]))
        named = set(documents_named(" ; ".join(result["missing_items"])))
        if reasons:
            named |= set(documents_named(reasons[0]["reason"]))
        return bool(wanted & named)
    return primary_category(result) == expected_reason


def expected_reason(outcome, actual):
    """The reason category an outcome corresponds to, in the terms of the rule above. None if it cannot be told."""
    if actual == "low":
        return "none"
    if actual == "medium":
        return "insurer_query"
    text = str(outcome.get("denial_reason") or "")
    category = reason_category(text) if text.strip() else "other"
    if category == "missing_document":
        return f"missing_document:{text}" if documents_named(text) else None
    return None if category == "other" else category


def _lesson_text(claim, predicted, actual, outcome, flagged=None):
    """A short lesson from one wrong prediction, written in code. Returns (text, documents it names).

    flagged: set when the risk level was right but the primary reason was wrong; it is the reason the
    review gave first (an empty string if it gave none).
    """
    insurer, group = claim["insurer"], procedure_group(claim.get("procedure"))
    kind = f"{group} claims" if group in dict(PROCEDURE_GROUPS) else f"{claim.get('procedure', 'similar')} claims"
    reason = str(outcome.get("denial_reason") or "").strip().rstrip(".")
    documents = documents_named(reason) if actual == "high" else []
    about = f"{claim['claim_id']} ({claim.get('procedure', 'procedure not recorded')}, {insurer})"
    if flagged is not None:
        was = reason or {"low": "none: it was approved without any issue",
                         "medium": "a query from the insurer before approval"}.get(actual, "not recorded")
        text = (f"Lesson from {claim['claim_id']}: the review rated {about} {predicted} risk, which was right, "
                f"but flagged it for {flagged.strip().rstrip('.')[:160] if flagged.strip() else 'no particular reason'}; "
                f"actual reason: {was}. ")
        if documents:
            text += (f"Check for the {' and the '.join(documents)} on {insurer} {kind} before submitting, "
                     "and treat its absence as high risk.")
        else:
            text += f"On similar {insurer} {kind}, look for the actual reason first."
        return text, documents
    text = (f"Lesson from {claim['claim_id']}: the review predicted {predicted} risk for {about}, but the claim was "
            f"{str(outcome['outcome']).lower()}" + (f". Reason given: {reason}" if reason else "") + ". ")
    if documents:
        text += (f"Check for the {' and the '.join(documents)} on {insurer} {kind} before submitting, "
                 "and treat its absence as high risk.")
    elif RISK_LEVELS.index(actual) < RISK_LEVELS.index(predicted):
        text += f"Similar {insurer} {kind} are less risky than predicted: expect {actual} risk unless something else is wrong."
    else:
        text += f"Rate similar {insurer} {kind} as {actual} risk when the same reason applies."
    return text, documents


def _compare_with_prediction(claim, outcome, client, bank_id):
    """Compare an outcome with the saved prediction; when the prediction was wrong, retain a lesson.

    Wrong means the risk level was wrong, or the risk level was right but the primary reason was wrong
    (by the eval_v2.py rule above). Returns {"predicted", "expected", "risk_matched", "reason_matched",
    "matched", "lesson"}; the match fields are None when there is nothing to compare.
    """
    entries = _load_predictions()
    entry = entries.setdefault(claim["claim_id"], {"claim_id": claim["claim_id"], "insurer": claim["insurer"],
                                                   "procedure": claim.get("procedure", "")})
    prediction = entry.get("prediction") or {}
    predicted = prediction.get("risk_level")
    actual = expected_risk(outcome["outcome"])
    risk_matched = predicted == actual if predicted and actual else None
    reason_matched, wanted = None, expected_reason(outcome, actual) if actual else None
    if predicted and wanted:
        primary = prediction.get("primary_reason")
        reason_matched = reason_correct({"likely_reasons": [{"reason": primary}] if primary else [],
                                         "missing_items": prediction.get("missing_items") or []}, wanted)
    matched = None if risk_matched is None else risk_matched and reason_matched is not False
    lesson = None
    if matched is False:
        flagged = (prediction.get("primary_reason") or "") if risk_matched else None
        lesson, documents = _lesson_text(claim, predicted, actual, outcome, flagged)
        client.retain(
            bank_id=bank_id,
            content=lesson,
            context="lesson from a wrong prediction by the claim review agent",
            document_id=LESSON_PREFIX + claim["claim_id"],
            timestamp=datetime.now(IST).isoformat(timespec="seconds"),
            tags=[claim["insurer"], LESSON_TAG],
            metadata={"source": "lesson", "claim_id": claim["claim_id"], "lesson": lesson[:600],
                      "procedure": str(claim.get("procedure", "")),
                      "procedure_type": str(procedure_type(claim.get("procedure")) or ""),
                      "procedure_group": str(procedure_group(claim.get("procedure")) or ""),
                      "documents": "; ".join(documents), "predicted": predicted, "actual": actual,
                      "wrong": "risk level" if not risk_matched else "primary reason"},
        )
    entry["actual"] = {"outcome": str(outcome["outcome"]), "reason": str(outcome.get("denial_reason") or ""),
                       "expected_risk": actual, "risk_matched": risk_matched, "reason_matched": reason_matched,
                       "matched": matched, "lesson": lesson,
                       "logged_at": datetime.now(IST).isoformat(timespec="seconds")}
    _save_predictions(entries)
    return {"predicted": predicted, "expected": actual, "risk_matched": risk_matched,
            "reason_matched": reason_matched, "matched": matched, "lesson": lesson}


def _lessons_from(facts, skip_claim_id):
    """Group recalled lesson facts by lesson. Returns [{"claim_id", "text", "documents", "procedure_type", "procedure_group"}]."""
    lessons = {}
    for fact in facts:
        if not (fact.document_id or "").startswith(LESSON_PREFIX):
            continue
        meta = fact.metadata or {}
        claim_id = meta.get("claim_id") or fact.document_id[len(LESSON_PREFIX):]
        if claim_id == skip_claim_id or claim_id in lessons:
            continue
        lessons[claim_id] = {
            "claim_id": claim_id, "text": meta.get("lesson") or _clean(fact.text),
            "documents": [d for d in (meta.get("documents") or "").split("; ") if d],
            "procedure_type": meta.get("procedure_type"), "procedure_group": meta.get("procedure_group"),
        }
    return list(lessons.values())


def track_record():
    """How the agent's predictions have held up: counts, and the last 3 lessons. Read from data/predictions.json."""
    entries = list(_load_predictions().values())
    logged = [e for e in entries if e.get("actual")]
    compared = [e for e in logged if e["actual"].get("matched") is not None]
    lessons = sorted((e for e in logged if e["actual"].get("lesson")), key=lambda e: e["actual"]["logged_at"], reverse=True)
    return {
        "predictions": sum(1 for e in entries if e.get("prediction")),
        "outcomes_logged": len(logged),
        "compared": len(compared),  # outcomes that had a prediction to compare with
        "matched": sum(1 for e in compared if e["actual"]["matched"]),
        "lessons": [{"claim_id": e["claim_id"], "insurer": e.get("insurer"), "lesson": e["actual"]["lesson"]}
                    for e in lessons[:3]],
    }


def forget_predictions(claim_ids):
    """Drop saved predictions (and their logged outcomes and lessons) for these claims. Used by reset_demo.py."""
    entries = _load_predictions()
    kept = {k: v for k, v in entries.items() if k not in set(claim_ids)}
    if kept != entries:
        _save_predictions(kept)
    return sorted(set(entries) - set(kept))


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


def merge_cold_start(memory, general):
    """The cold start answer: what the few recalled claims support, plus a general check of the claim.

    memory: the answer formatted from memory with unbacked reasons kept, or None when nothing was recalled.
    general: the answer of the general check (the no-memory review), or None if it failed.
    A reason no past claim backs is marked "general": True, which the page shows as GENERAL_LABEL.
    The risk level is the higher of the two. Returns None when both are None.
    """
    answers = [a for a in (memory, general) if a]
    if not answers:
        return None

    def key(reason):
        category = reason_category(reason["reason"])
        if category == "missing_document":
            return category, frozenset(documents_named(reason["reason"]))
        return category, reason["reason"].strip().lower() if category == "other" else None

    reasons, seen = [], set()
    for answer in answers:
        for reason in answer["likely_reasons"]:
            if key(reason) in seen:
                continue
            seen.add(key(reason))
            backed = answer is memory and bool(reason["claim_ids"])
            reasons.append(dict(reason) if backed else {"reason": reason["reason"], "claim_ids": [], "general": True})

    def union(field):
        items = []
        for answer in answers:
            items += [i for i in answer[field] if i.strip().lower() not in {x.strip().lower() for x in items}]
        return items

    return {"risk_level": max((a["risk_level"] for a in answers), key=RISK_LEVELS.index),
            "likely_reasons": reasons, "dropped_reasons": [],
            "fixes": union("fixes"), "missing_items": union("missing_items"),
            "cited_claims": list(memory["cited_claims"]) if memory else []}


def review_query(claim):
    """The recall query for a claim under review."""
    return (
        f"{claim['claim_type']} claim for {claim['procedure']} ({claim['diagnosis']}), "
        f"{claim['room_category']} at {_rs(claim['room_rent_per_day'])} per day, "
        f"policy {claim['policy_age_months']} months old: past denials, deductions, queries and approvals"
    )


def recall_for_review(client, claim, bank_id=BANK_ID):
    """Recall for one review. Returns (lessons, past claims with this insurer)."""
    insurer, query = claim["insurer"], review_query(claim)
    recalled = client.recall(bank_id=bank_id, query=query, budget="mid",
                             tags=[insurer], tags_match="any_strict")
    # lessons from earlier wrong predictions with this insurer (tagged with the insurer AND "lesson")
    lesson_facts = client.recall(bank_id=bank_id, query=query, budget="low",
                                 tags=[insurer, LESSON_TAG], tags_match="all_strict").results
    lessons = _lessons_from(list(lesson_facts) + list(recalled.results), claim["claim_id"])
    # observations carry no document_id, so only world and experience facts can be cited
    # ... and never the claim under review itself, if its outcome was logged earlier
    # ... and lessons are not past claims
    facts = [r for r in recalled.results if r.type in ("world", "experience")
             and r.document_id and r.document_id != claim["claim_id"]
             and not r.document_id.startswith((LESSON_PREFIX, APPEAL_PREFIX))]
    return lessons, group_past_claims(facts)


# ---------------------------------------------------------------- public API


def review_claim(claim, use_memory=True, status=None, save=True, bank_id=BANK_ID):
    """Review a claim before submission.

    save: record the prediction in data/predictions.json (the evaluations pass False).
    bank_id: the Hindsight bank to recall from and reflect on (curve.py uses smaller banks).

    status: optional callable(str) the UI can pass to show progress, e.g. "Rate limited, retrying in 12s".
    Returns risk_level, likely_reasons, fixes, missing_items, cited_claims, plus the evidence behind them.

    Cold start: with memory on, when fewer than COLD_START_BELOW past claims are recalled for the insurer,
    the claim also gets a general check (the no-memory review). Its reasons are kept without a backing
    past claim, marked "general": True, and count towards the risk level. "cold_start" is True in the result.
    """
    started = time.perf_counter()
    result = {"claim_id": claim["claim_id"], "insurer": claim["insurer"], "used_memory": use_memory,
              "insurer_summary": None, "past_claims": [], "lessons": [], "reasoning": "", "timings": {}}

    if not use_memory:
        _say(status, "Writing the report (no memory used)")
        answer, tokens, model = format_answer(SYSTEM_NO_MEMORY, f"NEW CLAIM\n{claim_summary(claim)}", set(),
                                              require_backing=False, status=status)
    else:
        insurer = claim["insurer"]
        with _hindsight() as client:
            _say(status, f"Recalling past claims with {insurer}")
            t0 = time.perf_counter()
            result["lessons"], result["past_claims"] = recall_for_review(client, claim, bank_id)
            result["timings"]["recall_s"] = round(time.perf_counter() - t0, 1)
            cold = result["cold_start"] = len(result["past_claims"]) < COLD_START_BELOW
            lesson_note = ""
            if result["lessons"]:
                lesson_note = ("\n\nLessons from earlier wrong predictions with this insurer. Apply one only if "
                               "this claim is a related kind of claim and has the same gap:\n"
                               + "\n".join(f"- {lesson['text']}" for lesson in result["lessons"]))

            # with nothing recalled there is nothing to reason over: the general check below does the review
            from_memory = bool(result["past_claims"] or result["lessons"])
            if from_memory:
                _say(status, f"Reasoning over {len(result['past_claims'])} past claims")
                t0 = time.perf_counter()
                reflected = client.reflect(
                    bank_id=bank_id,
                    query=(
                        f"A new claim is about to be submitted to {insurer}.\n{claim_summary(claim)}\n\n"
                        "Based on past claims with this insurer: is it likely to be approved cleanly, queried, "
                        "reduced or denied, and why? What is missing from it, and which fixes worked before? "
                        "A past denial reason applies only if this claim has the same gap: compare its documents "
                        "and facts with what the denied claims lacked and with what the approved claims had. "
                        "If it already has everything, say it should be approved. Name the past claim IDs you rely on. "
                        f"Rely only on other claims: ignore any earlier record of {claim['claim_id']} itself."
                        + lesson_note
                    ),
                    budget="low", tags=[insurer], tags_match="any_strict",
                )
                result["reasoning"] = reflected.text or ""
                result["timings"]["reflect_s"] = round(time.perf_counter() - t0, 1)

        t0 = time.perf_counter()
        result["insurer_summary"] = insurer_summary(insurer, bank_id=bank_id)  # cached after the first call per insurer
        result["timings"]["summary_s"] = round(time.perf_counter() - t0, 1)

        answer, tokens, model = None, None, None
        if from_memory:
            _say(status, "Writing the report")
            user = _build_memory_prompt(claim, result["reasoning"], result["past_claims"],
                                        result["insurer_summary"]["text"])
            allowed = {c["claim_id"] for c in result["past_claims"]}
            # where history exists a reason needs a backing past claim; in a cold start it is kept without one
            answer, tokens, model = format_answer(SYSTEM_WITH_MEMORY, user, allowed, require_backing=not cold,
                                                  status=status)
        if cold:
            _say(status, f"Writing the report (general check: fewer than {COLD_START_BELOW} past claims with {insurer})")
            general, general_tokens, general_model = format_answer(
                SYSTEM_NO_MEMORY, f"NEW CLAIM\n{claim_summary(claim)}", set(), require_backing=False, status=status)
            answer = merge_cold_start(answer, general)
            tokens = (tokens or 0) + (general_tokens or 0) or None
            model = model or general_model

    if answer is None:  # Claude and Groq both failed: still give the desk something usable
        answer = {"risk_level": "medium", "likely_reasons": [], "dropped_reasons": [], "fixes": [],
                  "missing_items": [],
                  "cited_claims": [{"claim_id": c["claim_id"], "reason": c["facts"][0][:160]}
                                   for c in result["past_claims"]]}
        result["formatting_failed"] = True
        _say(status, "Could not format the answer; showing the recalled claims instead")

    if is_reimbursement(claim):  # a reimbursement claim never needs a pre-authorisation request
        answer["missing_items"] = [item for item in answer["missing_items"] if not PREAUTH.search(item)]
    result["missing_documents"] = []
    if use_memory and not result.get("formatting_failed"):
        result["missing_documents"] = apply_document_check(claim, result["past_claims"], answer, result["lessons"])

    # a reason that cites the claim a recalled lesson came from also shows that lesson
    lesson_claims = {lesson["claim_id"] for lesson in result["lessons"]}
    for reason in answer["likely_reasons"]:
        ids = set(reason.get("lesson_ids", [])) | (lesson_claims & set(reason.get("claim_ids", [])))
        if ids:
            reason["lesson_ids"] = sorted(ids)

    outcomes = {c["claim_id"]: c["outcome"] for c in result["past_claims"]}
    for cited in answer["cited_claims"]:
        cited["outcome"] = outcomes.get(cited["claim_id"])
    result.update(answer)
    result["model"] = model  # which model wrote the report; None if formatting failed
    result["groq_prompt_tokens"] = tokens  # prompt tokens of whichever model answered (name kept for app.py)
    result["timings"]["total_s"] = round(time.perf_counter() - started, 1)
    if save and not result.get("formatting_failed"):
        save_prediction(claim, result)
    return result


def log_outcome(claim, outcome, bank_id=BANK_ID, refresh_summary=True):
    """Retain what happened to a claim so future reviews can cite it, then refresh that insurer's summary.

    The outcome is also compared with the prediction saved for this claim. When the prediction was wrong,
    a short lesson is retained as well (tags: the insurer and "lesson"). The comparison is returned
    under "prediction": {"predicted", "expected", "matched", "lesson"}.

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
    # "procedure" lets the document check match this claim to later claims of the same procedure type
    metadata = {"claim_id": claim["claim_id"], "outcome": str(outcome["outcome"]), "source": "logged",
                "procedure": str(claim.get("procedure", ""))}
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
        comparison = _compare_with_prediction(claim, outcome, client, bank_id)
    result = {"success": response.success, "claim_id": claim["claim_id"], "bank_id": bank_id,
              "prediction": comparison}
    if refresh_summary:
        result["insurer_summary"] = insurer_summary(claim["insurer"], refresh=True, bank_id=bank_id)
    return result


# ---------------------------------------------------------------- appeal and query-reply drafter

APPEAL_RESULTS = ("succeeded", "partly", "failed")
# A fact that says the billing desk tried something after the insurer's first decision.
ATTEMPT_WORDS = re.compile(r"appeal|resubmi|re-?fil|obtain|secured|submitt|supplied|furnish|provided|attempt|"
                           r"certificate|responded|replied|clarif", re.I)
# How the attempt ended, read from the wording of the recalled facts. Checked in this order.
RESULT_PATTERNS = [
    ("partly", r"reduced|partly|partially|in part\b|revers\w* .{0,40}deduction"),
    ("failed", r"\brejected\b|\bstood\b|standing|upheld|upholding|confirming the denial|failed to|could not|not accepted"),
    ("succeeded", r"overturn|approval|approved|settled|paid in full|was processed|reversed"),
]
DRAFT_CATEGORY_PATTERNS = {  # does a past claim's memory show the same kind of reason?
    "room_rent": dict(CATEGORY_PATTERNS)["room_rent"],
    "waiting_period": dict(CATEGORY_PATTERNS)["waiting_period"],
    "insurer_query": r"\bquer(y|ies|ied)\b|clarification",
}
WRITER_SCHEMA = {
    "type": "object",
    "properties": {
        "draft": {"type": "string"},
        "enclosures": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["draft", "enclosures"],
    "additionalProperties": False,
}
WRITER_SYSTEM = """You draft letters for the billing desk of a hospital in India. The desk will review and edit your draft before sending it.

Write {kind_instruction}

Rules:
- Use only facts stated in THE CLAIM and THE INSURER'S DECISION. Do not invent any fact, number, date, test result or clinical detail.
- For anything the letter needs that is not given (policy number, claim reference at the insurer, letter date, name and designation of the signatory, hospital name and address, contact details), write a placeholder in square brackets, for example [Policy number].
- Never mention any other patient or any other claim, and never mention a claim ID other than this claim's own. The notes on what has worked before are guidance for your approach only; do not refer to them or to past cases in the letter.
- Do not state that a document is enclosed unless it is in the claim's attached documents or is a document the insurer asked for that the hospital must now supply. List the second kind under the enclosures as well.
- Plain, formal Indian English. Write every rupee amount exactly as one of the strings under FIXED AMOUNTS, character for character (for example Rs 2,26,350). Do not reformat, round, convert to words, add or combine amounts, and do not use any amount that is not in that list. No headings other than a subject line. End the letter with an "Enclosures:" list.

Return JSON with two keys: "draft" (the full text of the letter, with line breaks) and "enclosures" (the same enclosure names as in the letter, one per item, without numbering)."""
KIND_INSTRUCTIONS = {
    "appeal": "a formal appeal letter to the insurer or its TPA asking it to reconsider the denial or deduction. "
              "State the claim, the decision being appealed, the grounds for reconsideration, and the specific request. About 200 to 300 words.",
    "query_reply": "a short reply to the insurer's query. Answer what was asked, say what is enclosed, and ask for the claim to be processed. About 80 to 140 words.",
}


def _recall_facts(client, bank_id, query, tags, tags_match="any_strict", budget="mid"):
    return [r for r in client.recall(bank_id=bank_id, query=query, budget=budget, tags=tags, tags_match=tags_match).results
            if r.type in ("world", "experience") and r.document_id]


def _past_attempts(facts, category, wanted_documents, skip_claim_id):
    """From recalled facts, find past claims with the same kind of reason where the desk tried a fix, appeal or reply.

    Returns [{"claim_id", "result": succeeded/partly/failed, "fix": the fact describing what was tried, "source"}].
    A logged appeal result (APPEAL-<claim ID>) is read from its stored metadata and replaces anything
    inferred from wording for the same claim.
    """
    by_claim, logged = {}, {}
    for fact in facts:
        doc = fact.document_id
        if doc.startswith(LESSON_PREFIX):
            continue
        if doc.startswith(APPEAL_PREFIX):
            meta = fact.metadata or {}
            claim_id = meta.get("claim_id") or doc[len(APPEAL_PREFIX):]
            if claim_id != skip_claim_id and meta.get("result") in APPEAL_RESULTS and \
                    meta.get("reason_category") in (category, None, ""):
                logged[claim_id] = {"claim_id": claim_id, "result": meta["result"],
                                    "fix": meta.get("approach") or _clean(fact.text), "source": "logged appeal result"}
            continue
        if doc != skip_claim_id:
            by_claim.setdefault(doc, []).append(_clean(fact.text))

    attempts = dict(logged)
    for claim_id, texts in by_claim.items():
        if claim_id in attempts:
            continue
        blob = " ".join(texts)
        if category == "missing_document":
            same = any(GAP_WORDS.search(t) and documents_named(t) for t in texts)
        elif category in DRAFT_CATEGORY_PATTERNS:
            same = bool(re.search(DRAFT_CATEGORY_PATTERNS[category], blob, re.I))
        else:
            same = True  # a reason the rule cannot classify: count every attempt with this insurer
        tried = [t for t in texts if ATTEMPT_WORDS.search(t)]
        if not same or not tried:
            continue
        # read the result from one fact about the attempt itself; fall back to everything recalled about the claim
        result, fix = next(((name, text) for text in tried + [blob] for name, pattern in RESULT_PATTERNS
                            if re.search(pattern, text, re.I)), (None, None))
        if result is None:
            continue
        fix = tried[0] if fix is blob else fix
        attempts[claim_id] = {"claim_id": claim_id, "result": result, "fix": fix[:260], "source": "past claim"}
    # same document first when the reason is a missing document
    ordered = sorted(attempts.values(), key=lambda a: 0 if set(documents_named(a["fix"])) & set(wanted_documents) else 1)
    return ordered


def _recommend(counts, insurer):
    """The recommendation and its one-line reason, from the counts alone."""
    total = counts["total"]
    if total < 2:
        return "no history", (f"Memory recalled {total} past attempt{'s' if total != 1 else ''} with {insurer} "
                              "for this kind of reason, too few to judge.")
    tally = (f"In {total} recalled past attempts with {insurer} for this kind of reason, {counts['succeeded']} succeeded"
             f"{', ' + str(counts['partly']) + ' partly' if counts['partly'] else ''}, {counts['failed']} failed.")
    if counts["succeeded"] * 2 > total:
        return "appeal", tally
    if counts["failed"] * 2 > total:
        return "unlikely to succeed", tally
    return "appeal with caution", tally


def _scrub(text):
    """Remove claim IDs from guidance passed to the letter writer."""
    return re.sub(r"\s*\b(?:claim )?CLM-\d+\b", " a past claim", text, flags=re.I).strip()


RUPEE_FIGURE = re.compile(r"(?:Rs\.?|INR|\u20b9|Rupees)\s*([\d,]+(?:\.\d+)?)", re.I)


def _fixed_amounts(claim, insurer_reason):
    """Every rupee amount the letter may use, as fixed strings with Indian grouping: label -> string."""
    amounts = {"Amount claimed": rupees_indian(claim["amount"]), "Sum insured": rupees_indian(claim["sum_insured"]),
               "Room rent per day": rupees_indian(claim["room_rent_per_day"])}
    for n, figure in enumerate(RUPEE_FIGURE.findall(f"{claim.get('notes', '')} {insurer_reason}"), 1):
        value = figure.replace(",", "").split(".")[0]
        if value.isdigit() and rupees_indian(value) not in amounts.values():
            amounts[f"Other amount {n} (from the notes or the insurer's reason)"] = rupees_indian(value)
    return amounts


def _amounts_altered(draft, allowed):
    """Rupee figures in the draft that are not exactly one of the fixed strings."""
    wrong = [m.group(0) for m in RUPEE_FIGURE.finditer(draft)
             if not any(draft.startswith(a, m.start()) and not draft[m.start() + len(a):m.start() + len(a) + 1].strip(" ").isdigit()
                        and draft[m.start() + len(a):m.start() + len(a) + 1] != "," for a in allowed)]
    return wrong


def _write_draft(system, user, forbidden, allowed_amounts, status=None):
    """The writer model with one retry, then the review model, then Groq as plain text.

    A draft that mentions another claim ID or a name from another claim, or that writes a rupee amount
    differently from the fixed strings, counts as a failure and is written again.
    Returns (data or None, model or None).
    """
    def check(data):
        draft = str(data["draft"]).strip()
        if not draft:
            raise ValueError("empty draft")
        altered = _amounts_altered(draft, allowed_amounts)
        if altered:
            raise ValueError(f"draft alters rupee amounts: {altered[:3]}")
        lowered = draft.lower()
        leaked = [word for word in forbidden if word.lower() in lowered]
        if leaked:
            raise ValueError(f"draft mentions another claim or patient: {leaked[:3]}")
        return {"draft": draft, "enclosures": [str(e).strip() for e in data.get("enclosures") or [] if str(e).strip()]}

    if os.getenv("ANTHROPIC_API_KEY"):
        client = anthropic.Anthropic(timeout=120.0, max_retries=1)
        for model in (CLAUDE_WRITER_MODEL, CLAUDE_WRITER_MODEL, CLAUDE_MODEL):
            try:
                response = client.messages.create(
                    model=model, max_tokens=6000, system=system, messages=[{"role": "user", "content": user}],
                    output_config={"format": {"type": "json_schema", "schema": WRITER_SCHEMA}},
                )
                if response.stop_reason != "end_turn":  # refusal or cut short
                    raise ValueError(f"Claude stopped with {response.stop_reason}")
                text = next(block.text for block in response.content if block.type == "text")
                return check(json.loads(text)), model
            except Exception as exc:
                _say(status, f"Draft attempt on {model} failed ({type(exc).__name__}), trying again")
    try:
        text, _, model = _groq_call(Groq(max_retries=0), [{"role": "system", "content": system},
                                                           {"role": "user", "content": user}], False, status)
        return check(json.loads(text[text.index("{"): text.rindex("}") + 1])), model
    except Exception as exc:
        _say(status, f"Groq draft failed ({type(exc).__name__})")
    return None, None


def _mark_enclosures(names, claim, insurer_reason):
    """Mark each enclosure attached or needed, from the claim's own documents. Documents the insurer named are always listed."""
    attached = claim.get("documents_attached") or []
    attached_known = set(documents_named(" ; ".join(attached)))
    names = list(names)
    for label in documents_named(insurer_reason):
        if not any(label in documents_named(n) for n in names):
            names.append(label)
    marked, seen = [], set()
    for name in names:
        key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        known = set(documents_named(name))
        plain = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
        has = (bool(known) and known <= attached_known) or (not known and any(
            key in plain(doc) or plain(doc) in key for doc in attached))
        marked.append({"name": name, "status": "attached" if has else "needed"})
    return marked


def draft_response(claim, outcome, insurer_reason, status=None, bank_id=BANK_ID):
    """Draft an appeal (denial or deduction) or a query reply, with a recommendation based on memory.

    Everything about past attempts comes from Hindsight recall and reflect; data/claims.json is not read.
    Returns recommendation, attempts (counts), worked, failed, partly, analysis, supporting_claims,
    draft, enclosures [{"name", "status": attached/needed}], model, plus timings.
    """
    started = time.perf_counter()
    insurer, reason = claim["insurer"], str(insurer_reason or "").strip()
    kind = "query_reply" if "query" in str(outcome).lower() else "appeal"
    category = "insurer_query" if kind == "query_reply" else (reason_category(reason) if reason else "other")
    wanted_documents = documents_named(reason)
    timings = {}

    query = (f"{outcome} by {insurer}. Reason given: {reason or 'not recorded'}. "
             "Past claims with the same kind of reason: what the billing desk did next "
             "(resubmission, appeal, reply to the query) and the final result")
    with _hindsight() as client:
        _say(status, f"Recalling what was tried before with {insurer}")
        t0 = time.perf_counter()
        facts = _recall_facts(client, bank_id, query, [insurer])
        facts += _recall_facts(client, bank_id, query, [insurer, APPEAL_TAG], "all_strict", "low")
        lesson_facts = _recall_facts(client, bank_id, query, [insurer, LESSON_TAG], "all_strict", "low")
        timings["recall_s"] = round(time.perf_counter() - t0, 1)
        lessons = _lessons_from(lesson_facts + facts, claim["claim_id"])
        attempts = _past_attempts(facts, category, wanted_documents, claim["claim_id"])
        counts = {name: sum(1 for a in attempts if a["result"] == name) for name in APPEAL_RESULTS}
        counts["total"] = len(attempts)
        recommendation, why = _recommend(counts, insurer)

        _say(status, f"Reasoning over {counts['total']} past attempts")
        t0 = time.perf_counter()
        reflected = client.reflect(
            bank_id=bank_id,
            query=(f"{insurer} has returned this decision on a claim: {outcome}. Reason given: {reason or 'not recorded'}.\n"
                   f"{claim_summary(claim)}\n\n"
                   "From past claims with this insurer that had the same kind of reason: which fixes, appeals or replies "
                   "worked, which did not, and why? Say what the billing desk should do this time. Be brief and name the "
                   f"past claim IDs you rely on. Ignore any earlier record of {claim['claim_id']} itself."
                   + ("\n\nLessons from earlier wrong predictions with this insurer:\n"
                      + "\n".join(f"- {lesson['text']}" for lesson in lessons) if lessons else "")),
            budget="low", tags=[insurer], tags_match="any_strict",
        )
        timings["reflect_s"] = round(time.perf_counter() - t0, 1)
    analysis = reflected.text or ""

    # names and claim IDs from other claims must not reach the letter
    own = {claim["claim_id"].lower(), str(claim.get("patient_name", "")).lower(), insurer.lower(),
           str(claim.get("tpa", "")).lower(), "billing desk", "hospital", "tpa", "insurer", "patient"}
    forbidden = {a["claim_id"] for a in attempts} | set(re.findall(r"CLM-\d+", analysis))
    for fact in facts:
        if fact.document_id == claim["claim_id"]:
            continue
        forbidden.add(fact.document_id.removeprefix(APPEAL_PREFIX))
        involving = re.search(r"\| Involving: ([^|]+)", fact.text or "")
        for name in (involving.group(1).split(",") if involving else []):
            name = name.strip()
            if len(name.split()) >= 2 and name.lower() not in own and not any(name.lower() in o or o in name.lower() for o in own if o):
                forbidden.add(name)
    forbidden.discard(claim["claim_id"])

    def lines(result):
        return [f"- {_scrub(a['fix'])}" for a in attempts if a["result"] == result][:4]
    guidance = (f"Recommendation from past attempts: {recommendation}. {why}\n"
                + ("What worked before with this insurer:\n" + "\n".join(lines("succeeded") + lines("partly")) + "\n" if lines("succeeded") or lines("partly") else "")
                + ("What did not work:\n" + "\n".join(lines("failed")) + "\n" if lines("failed") else ""))
    amounts = _fixed_amounts(claim, reason)
    user = (f"THE CLAIM\n{claim_summary(claim, rupees_indian)}\n\n"
            f"THE INSURER'S DECISION\nOutcome: {outcome}\nReason given: {reason or 'not recorded'}\n\n"
            "FIXED AMOUNTS (use these strings exactly)\n" + "\n".join(f"{k}: {v}" for k, v in amounts.items()) + "\n\n"
            f"GUIDANCE (not to be mentioned in the letter)\n{guidance}")
    _say(status, "Writing the draft")
    t0 = time.perf_counter()
    written, model = _write_draft(WRITER_SYSTEM.format(kind_instruction=KIND_INSTRUCTIONS[kind]), user, forbidden,
                                  set(amounts.values()), status)
    timings["write_s"] = round(time.perf_counter() - t0, 1)
    timings["total_s"] = round(time.perf_counter() - started, 1)

    return {
        "claim_id": claim["claim_id"], "insurer": insurer, "kind": kind, "outcome": str(outcome),
        "insurer_reason": reason, "reason_category": category,
        "recommendation": recommendation, "recommendation_reason": why, "attempts": counts,
        "worked": [{"claim_id": a["claim_id"], "fix": a["fix"]} for a in attempts if a["result"] == "succeeded"],
        "partly": [{"claim_id": a["claim_id"], "fix": a["fix"]} for a in attempts if a["result"] == "partly"],
        "failed": [{"claim_id": a["claim_id"], "fix": a["fix"]} for a in attempts if a["result"] == "failed"],
        "supporting_claims": [{"claim_id": a["claim_id"], "result": a["result"], "line": a["fix"], "source": a["source"]}
                              for a in attempts],
        "analysis": analysis, "lessons": lessons,
        "draft": written["draft"] if written else None, "draft_failed": written is None,
        "enclosures": _mark_enclosures(written["enclosures"] if written else [], claim, reason),
        "amounts": amounts, "model": model, "timings": timings,
    }


def log_appeal_result(claim, result, approach, insurer_reason="", bank_id=BANK_ID):
    """Retain how an appeal or query reply ended and the approach used, so later drafts can count it.

    result: succeeded, partly or failed. Stored as its own document (APPEAL-<claim ID>), tagged with the
    insurer and "appeal". The reason defaults to the one logged with the claim's outcome.
    """
    result = str(result).lower().split()[0]
    if result not in APPEAL_RESULTS:
        raise ValueError(f"result must be one of {APPEAL_RESULTS}")
    entries = _load_predictions()
    entry = entries.setdefault(claim["claim_id"], {"claim_id": claim["claim_id"], "insurer": claim["insurer"],
                                                   "procedure": claim.get("procedure", "")})
    actual = entry.get("actual") or {}
    reason = str(insurer_reason or actual.get("reason") or "").strip()
    category = "insurer_query" if "query" in str(actual.get("outcome", "")).lower() else (
        reason_category(reason) if reason else "other")
    approach = str(approach or "").strip() or "not recorded"
    wording = {"succeeded": "succeeded: the insurer reversed its decision", "partly": "partly succeeded: the insurer reversed part of its decision",
               "failed": "failed: the insurer's decision stood"}[result]
    content = (f"Appeal result for claim {claim['claim_id']} ({claim.get('procedure', 'procedure not recorded')}, "
               f"{claim['insurer']}). Reason the insurer gave: {reason or 'not recorded'}. "
               f"Approach used by the billing desk: {approach}. Result: the appeal {wording}.")
    with _hindsight() as client:
        response = client.retain(
            bank_id=bank_id, content=content,
            context="result of an appeal or query reply, logged by the billing desk",
            document_id=APPEAL_PREFIX + claim["claim_id"],
            timestamp=datetime.now(IST).isoformat(timespec="seconds"),
            tags=[claim["insurer"], APPEAL_TAG],
            metadata={"source": "appeal", "claim_id": claim["claim_id"], "result": result,
                      "approach": approach[:400], "reason": reason[:300], "reason_category": category,
                      "procedure": str(claim.get("procedure", ""))},
        )
    entry["appeal"] = {"result": result, "approach": approach,
                       "logged_at": datetime.now(IST).isoformat(timespec="seconds")}
    _save_predictions(entries)
    return {"success": response.success, "claim_id": claim["claim_id"], "result": result}


def logged_outcomes():
    """What the desk has logged for each claim, from data/predictions.json: {claim_id: {"outcome", "reason", "appeal"}}."""
    return {claim_id: {"outcome": e["actual"]["outcome"], "reason": e["actual"].get("reason", ""),
                       "appeal": (e.get("appeal") or {}).get("result")}
            for claim_id, e in _load_predictions().items() if e.get("actual")}
