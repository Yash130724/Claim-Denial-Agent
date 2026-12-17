"""Claim Denial Agent: Streamlit front end for the hospital billing desk.

Run:  streamlit run app.py
"""

import json
import re
from datetime import date
from pathlib import Path

import streamlit as st

import agent

st.set_page_config(page_title="Claim Denial Agent", layout="wide")

ROOT = Path(__file__).parent
DEMO_CLAIMS = json.loads((ROOT / "data" / "demo_claims.json").read_text(encoding="utf-8"))
INSURERS = {
    "Neelkanth General Insurance": "MediSetu TPA Services",
    "Dhruvtara Health Insurance": "ClaimSaathi TPA",
    "Samudra Assurance": "Swasthya Sahayak TPA",
    "Vatsalya Health Insurance": "CareBridge TPA Services",
}
CLAIM_TYPES = ["Cashless pre-authorisation", "Reimbursement"]
POLICY_TYPES = ["Individual health policy", "Family floater", "Family floater with top-up",
                "Group corporate policy", "Senior citizen policy"]
ROOMS = ["General ward", "Twin-sharing room", "Single private room", "Deluxe room", "Suite"]
OUTCOMES = ["Approved", "Approved after query", "Partially approved", "Denied"]
RISK_COLOUR = {"high": "red", "medium": "orange", "low": "green"}
OUTCOME_COLOUR = {"denied": "red", "partially approved": "orange", "approved": "green"}
BLANK = "New claim (blank form)"
DEMO_LABELS = {f"{c['claim_id']}: {c['procedure']} ({c['insurer'].split()[0]})": c for c in DEMO_CLAIMS}


# ---------------------------------------------------------------- form state


def fill_form(claim):
    """Copy a claim (or blank defaults) into the form's widget state."""
    s = st.session_state
    s.f_claim_id = claim.get("claim_id", "")
    s.f_patient_name = claim.get("patient_name", "")
    s.f_patient_age = claim.get("patient_age", 40)
    s.f_insurer = claim.get("insurer", list(INSURERS)[0])
    s.f_claim_type = claim.get("claim_type", CLAIM_TYPES[0])
    s.f_policy_type = claim.get("policy_type", POLICY_TYPES[0])
    s.f_policy_start = date.fromisoformat(claim["policy_start_date"]) if claim else date(2024, 1, 1)
    s.f_admission = date.fromisoformat(claim["admission_date"]) if claim else date.today()
    s.f_sum_insured = claim.get("sum_insured", 500000)
    s.f_diagnosis = claim.get("diagnosis", "")
    s.f_procedure = claim.get("procedure", "")
    s.f_amount = claim.get("amount", 100000)
    s.f_stay = claim.get("length_of_stay_days", 2)
    s.f_room = claim.get("room_category", ROOMS[1])
    s.f_room_rent = claim.get("room_rent_per_day", 4000)
    s.f_documents = "\n".join(claim.get("documents_attached", []))
    s.f_notes = claim.get("notes", "")


def on_demo_change():
    fill_form(DEMO_LABELS.get(st.session_state.demo_choice, {}))
    st.session_state.pop("result", None)
    st.session_state.pop("reviewed_claim", None)


def months_between(start, end):
    return max(0, (end.year - start.year) * 12 + (end.month - start.month) - (1 if end.day < start.day else 0))


def claim_from_form():
    s = st.session_state
    return {
        "claim_id": s.f_claim_id.strip(),
        "patient_name": s.f_patient_name.strip(),
        "patient_age": int(s.f_patient_age),
        "insurer": s.f_insurer,
        "tpa": INSURERS[s.f_insurer],
        "claim_type": s.f_claim_type,
        "policy_type": s.f_policy_type,
        "policy_start_date": s.f_policy_start.isoformat(),
        "admission_date": s.f_admission.isoformat(),
        "policy_age_months": months_between(s.f_policy_start, s.f_admission),
        "sum_insured": int(s.f_sum_insured),
        "diagnosis": s.f_diagnosis.strip(),
        "procedure": s.f_procedure.strip(),
        "amount": int(s.f_amount),
        "length_of_stay_days": int(s.f_stay),
        "room_category": s.f_room,
        "room_rent_per_day": int(s.f_room_rent),
        "documents_attached": [d.strip() for d in s.f_documents.splitlines() if d.strip()],
        "notes": s.f_notes.strip(),
    }


def refresh_learned_count():
    try:
        st.session_state.learned = agent.claims_learned()
    except Exception as exc:
        st.session_state.learned = None
        st.session_state.learned_error = f"{type(exc).__name__}: {exc}"


if "f_claim_id" not in st.session_state:
    first = next(iter(DEMO_LABELS))
    st.session_state.demo_choice = first
    fill_form(DEMO_LABELS[first])
if "learned" not in st.session_state:
    refresh_learned_count()

# ---------------------------------------------------------------- top bar

title_col, count_col, toggle_col = st.columns([6, 2, 2], vertical_alignment="center")
with title_col:
    st.title("Claim Denial Agent")
    st.caption("City Hospital billing desk. Check a claim against past denials before it is submitted.")
with count_col:
    learned = st.session_state.learned
    st.metric("Learned from", f"{learned} claims" if learned is not None else "unavailable")
    if learned is None:
        st.caption(f"Could not reach memory. {st.session_state.get('learned_error', '')}")
with toggle_col:
    use_memory = st.toggle("Use memory", value=True, key="use_memory",
                           help="Off: the model reviews the claim with no knowledge of past claims.")

eval_file = ROOT / "data" / "eval_v2.json"
if eval_file.exists():
    report = json.loads(eval_file.read_text(encoding="utf-8"))
    total, risk, both = report["claims"], report["score"]["risk"], report["score"]["risk_and_reason"]
    with st.expander(f"Held-out test: risk level right on {risk['memory_on']} of {total} with memory, "
                     f"{risk['memory_off']} of {total} without. Risk level and reason both right on "
                     f"{both['memory_on']} of {total} with memory, {both['memory_off']} of {total} without."):
        names = {"room_rent": "Room rent above the cap", "missing_document": "Required document missing",
                 "waiting_period": "Pre-existing disease waiting period",
                 "insurer_query": "Insurer pays after queries", "none": "Nothing wrong"}
        st.table([{"What the claim was built with": names.get(key, key), "Claims": p["claims"],
                   "Risk, with memory": p["risk"]["memory_on"], "Risk, without": p["risk"]["memory_off"],
                   "Risk and reason, with memory": p["risk_and_reason"]["memory_on"],
                   "Risk and reason, without": p["risk_and_reason"]["memory_off"]}
                  for key, p in sorted(report["by_category"].items())])
        st.caption(f"{total} new synthetic claims the agent had never seen, not stored in memory, reviewed by "
                   f"{report.get('model', 'the model')}. A fixed rule written before the run decides whether "
                   "the review's first listed reason matches the expected one.")

st.divider()
left, centre, right = st.columns([3, 4, 3], gap="large")

# ---------------------------------------------------------------- left: claim form

with left:
    st.subheader("Claim")
    st.selectbox("Load a demo claim", [*DEMO_LABELS, BLANK], key="demo_choice", on_change=on_demo_change)
    a, b = st.columns(2)
    a.text_input("Claim ID", key="f_claim_id")
    b.selectbox("Claim type", CLAIM_TYPES, key="f_claim_type")
    a, b = st.columns([3, 1])
    a.text_input("Patient name", key="f_patient_name")
    b.number_input("Age", min_value=0, max_value=110, key="f_patient_age")
    st.selectbox("Insurer", list(INSURERS), key="f_insurer")
    st.caption(f"TPA: {INSURERS[st.session_state.f_insurer]}")
    st.selectbox("Policy type", POLICY_TYPES, key="f_policy_type")
    a, b = st.columns(2)
    a.date_input("Policy start date", key="f_policy_start")
    b.date_input("Admission date", key="f_admission")
    st.caption(f"Policy age at admission: "
               f"{months_between(st.session_state.f_policy_start, st.session_state.f_admission)} months")
    st.text_input("Diagnosis", key="f_diagnosis")
    st.text_input("Procedure", key="f_procedure")
    a, b = st.columns(2)
    a.number_input("Amount claimed (Rs)", min_value=0, step=1000, key="f_amount")
    b.number_input("Sum insured (Rs)", min_value=0, step=50000, key="f_sum_insured")
    a, b, c = st.columns([2, 1, 2])
    a.selectbox("Room category", ROOMS, key="f_room")
    b.number_input("Days", min_value=1, key="f_stay")
    c.number_input("Room rent per day (Rs)", min_value=0, step=500, key="f_room_rent")
    st.text_area("Documents attached (one per line)", key="f_documents", height=170)
    st.text_area("Notes (room rent cap, pre-existing conditions, waiting period)", key="f_notes", height=110)
    review_clicked = st.button("Review claim", type="primary", use_container_width=True)

claim = claim_from_form()

# ---------------------------------------------------------------- centre: risk report


def show_past_claim(past):
    colour = OUTCOME_COLOUR.get(past["outcome"], "gray")
    with st.expander(f"**{past['claim_id']}** · :{colour}[{past['outcome']}] · {past['facts'][0][:90]}"):
        for fact in past["facts"]:
            st.markdown(f"- {fact}")


def show_report(result):
    risk = result["risk_level"]
    badge = f"### :{RISK_COLOUR[risk]}-background[&nbsp;{risk.upper()} RISK&nbsp;]"
    if result.get("formatting_failed"):
        badge = "### :gray-background[&nbsp;RISK NOT RATED&nbsp;]"
    if not result["used_memory"]:
        badge += " &nbsp; :gray-background[no memory used]"
    st.markdown(badge)
    st.caption(f"{result['claim_id']} · {result['insurer']} · reviewed in {result['timings']['total_s']}s")

    if result.get("formatting_failed"):
        st.warning("The report could not be written just now, so this claim has no risk rating. "
                   "These are the past claims recalled from memory for this insurer.")
        for past in result["past_claims"]:
            show_past_claim(past)
        if not result["past_claims"]:
            st.write("No past claims were recalled.")
        return

    st.markdown("**Likely reasons**")
    if result["likely_reasons"]:
        for reason in result["likely_reasons"]:
            backing = f" ({', '.join(reason['claim_ids'])})" if reason["claim_ids"] else ""
            st.markdown(f"- {reason['reason']}{backing}")
    else:
        st.markdown("- None found.")
    if result.get("dropped_reasons"):
        st.caption(f"{len(result['dropped_reasons'])} suggested reason(s) left out because no past claim "
                   "with this insurer backs them.")

    st.markdown("**Fixes before submitting**")
    for fix in result["fixes"] or ["Nothing to fix."]:
        st.markdown(f"- {fix}")

    st.markdown("**Missing items**")
    for item in result["missing_items"] or ["Nothing missing."]:
        st.markdown(f"- {item}")

    st.markdown("**Cited past claims**")
    if not result["used_memory"]:
        st.caption("No citations: memory was not used for this review.")
        return
    if not result["cited_claims"]:
        st.caption("No past claims were cited.")
    facts = {p["claim_id"]: p["facts"] for p in result["past_claims"]}
    for cited in result["cited_claims"]:
        outcome = cited.get("outcome") or "unknown"
        colour = OUTCOME_COLOUR.get(outcome, "gray")
        with st.expander(f"**{cited['claim_id']}** · :{colour}[{outcome}] · {cited['reason']}"):
            for fact in facts.get(cited["claim_id"], []):
                st.markdown(f"- {fact}")
    with st.expander("Full reasoning from memory"):
        st.markdown(result["reasoning"] or "No reasoning returned.")


with centre:
    st.subheader("Risk report")
    if review_clicked:
        problems = [label for label, value in [("claim ID", claim["claim_id"]), ("diagnosis", claim["diagnosis"]),
                                               ("procedure", claim["procedure"])] if not value]
        if problems:
            st.error(f"Fill in the {', '.join(problems)} before reviewing.")
        else:
            try:
                with st.status("Reviewing claim", expanded=True) as box:
                    result = agent.review_claim(claim, use_memory=use_memory, status=box.write)
                    box.update(label=f"Review complete in {result['timings']['total_s']}s",
                               state="complete", expanded=False)
                st.session_state.result = result
                st.session_state.reviewed_claim = claim
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error(f"The review could not be completed. {type(exc).__name__}: {exc}")
    if "result" in st.session_state:
        show_report(st.session_state.result)
    elif not review_clicked:
        st.info("Load a demo claim or fill in the form, then choose Review claim.")

# ---------------------------------------------------------------- right: insurer panel

with right:
    insurer = claim["insurer"]
    st.subheader(f"What we've learned about {insurer}")
    refresh = st.button("Refresh from memory", key="refresh_summary")
    try:
        with st.spinner(f"Asking memory about {insurer}"):
            summary = agent.insurer_summary(insurer, refresh=refresh)
        # memory writes its headings as markdown titles; show them as bold lines so they fit the panel
        text = re.sub(r"^#{1,6}\s*(.+?)\s*$", r"**\1**", summary["text"], flags=re.M)
        st.markdown(text or "Nothing learned about this insurer yet.")
        if not use_memory:
            st.caption("Memory is off, so this is not used in the review.")
        st.caption(f"Updated {summary['updated_at'].replace('T', ' ')[:16]}. "
                   "Refreshes whenever an outcome is logged for this insurer.")
    except Exception as exc:
        st.warning(f"Could not load what we know about {insurer}. {type(exc).__name__}: {exc}")

    # read straight from the bank on every run, so an outcome appears here the moment it is saved
    st.markdown("**Recently learned**")
    try:
        recent = agent.recent_outcomes(insurer, limit=3)
        if not recent:
            st.caption(f"No outcomes logged for {insurer} yet. Log one below and it appears here.")
        for item in recent:
            outcome = agent._normalise_outcome(item["outcome"]) or item["outcome"].lower()
            colour = OUTCOME_COLOUR.get(outcome, "gray")
            reason = f": {item['reason']}" if item["reason"] else ""
            st.markdown(f"- **{item['claim_id']}** · :{colour}[{outcome}]{reason}")
    except Exception as exc:
        st.caption(f"Could not load recent outcomes. {type(exc).__name__}: {exc}")

# ---------------------------------------------------------------- bottom: log outcome

st.divider()
st.subheader("Log outcome")
target = st.session_state.get("reviewed_claim") or claim
flash = st.session_state.pop("flash", None)
if flash:
    st.success(flash)
if not target["claim_id"]:
    st.caption("Enter a claim ID above to log its outcome.")
else:
    st.caption(f"When the insurer responds, record what happened to {target['claim_id']} "
               f"({target['insurer']}) so the next review can learn from it.")
    with st.form("log_outcome", clear_on_submit=True):
        a, b, c = st.columns([2, 4, 4])
        outcome = a.selectbox("Outcome", OUTCOMES)
        denial_reason = b.text_input("Reason given by the insurer (denial, deduction or query)")
        fix_applied = c.text_input("Fix applied by the billing desk")
        saved = st.form_submit_button("Save outcome", type="primary")
    if saved:
        try:
            with st.spinner(f"Saving to memory and updating what we know about {target['insurer']}"):
                agent.log_outcome(target, {"outcome": outcome, "denial_reason": denial_reason.strip(),
                                           "fix_applied": fix_applied.strip()})
                refresh_learned_count()
            st.session_state.flash = (f"Learned from this outcome: {target['claim_id']} ({outcome.lower()}) "
                                      f"is now in memory for {target['insurer']}.")
            st.rerun()
        except Exception as exc:
            st.error(f"The outcome could not be saved. {type(exc).__name__}: {exc}")
