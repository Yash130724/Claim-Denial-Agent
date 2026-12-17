"""Generate synthetic Indian hospital claims.

Writes data/claims.json (60 past claims with outcomes) and
data/demo_claims.json (5 held-out new claims, no outcomes).

Every fact is computed in code: names, procedures, amounts, room rent,
deductions, payouts, policy dates and documents. Groq only writes the wording
of denial_reason and fix_applied, using the numbers it is given. A validation
step at the end re-checks every claim.

Run:  python data/generate.py
"""

import json
import os
import random
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

sys.stdout.reconfigure(encoding="utf-8")

MODEL = "openai/gpt-oss-120b"
BATCH_SIZE = 6  # small batches stay under Groq's free-tier tokens-per-minute cap
RATE_LIMIT_WAIT_S = 60
DATA_DIR = Path(__file__).parent
PARTIAL = DATA_DIR / "_partial.json"  # finished batches, so a failed run can resume
SEED = 11

# ---------------------------------------------------------------- reference data

# Four fictional insurers, one repeating pattern each.
INSURERS = {
    "room_rent": ("Neelkanth General Insurance", "MediSetu TPA Services"),
    "cardiac_docs": ("Dhruvtara Health Insurance", "ClaimSaathi TPA"),
    "ped_waiting": ("Samudra Assurance", "Swasthya Sahayak TPA"),
    "slow_lenient": ("Vatsalya Health Insurance", "CareBridge TPA Services"),
}
CARDIAC_INSURER = INSURERS["cardiac_docs"][0]
CLAIM_TYPES = ["Cashless pre-authorisation", "Reimbursement"]
SUM_INSURED_OPTIONS = [200000, 300000, 500000, 750000, 1000000, 1500000]
ROOM_RENT_CAP_PERCENT = 1  # Neelkanth: 1% of sum insured per day
EXEMPT_SHARE = 0.35  # share of non-room charges (medicines, consumables, implants) not scaled down

# procedure, diagnosis, min amount, max amount, min stay, max stay, min age, max age, gender or None
GENERAL = [
    ("Laparoscopic appendectomy", "Acute appendicitis", 60000, 120000, 2, 3, 18, 50, None),
    ("Laparoscopic cholecystectomy", "Symptomatic gallstone disease (cholelithiasis)", 70000, 140000, 2, 3, 28, 65, None),
    ("Laparoscopic inguinal hernia mesh repair", "Right inguinal hernia", 60000, 120000, 1, 2, 30, 70, "M"),
    ("Total knee replacement (unilateral)", "Advanced osteoarthritis of the knee", 180000, 320000, 4, 6, 55, 78, None),
    ("Total hip replacement", "Fracture neck of femur", 220000, 380000, 5, 7, 58, 80, None),
    ("Cataract surgery with intraocular lens (phacoemulsification)", "Senile cataract", 30000, 70000, 1, 1, 55, 80, None),
    ("Ureteroscopic lithotripsy (URSL) with DJ stenting", "Ureteric calculus", 70000, 140000, 2, 3, 25, 60, None),
    ("Medical management of dengue fever", "Dengue fever with thrombocytopenia", 40000, 110000, 3, 5, 18, 60, None),
    ("Medical management of community-acquired pneumonia", "Community-acquired pneumonia", 50000, 130000, 4, 6, 30, 75, None),
    ("Total abdominal hysterectomy", "Fibroid uterus with menorrhagia", 90000, 180000, 3, 4, 38, 55, "F"),
    ("Open reduction and internal fixation (ORIF) of tibia", "Closed fracture of the tibial shaft", 90000, 200000, 3, 5, 20, 65, None),
    ("Functional endoscopic sinus surgery (FESS)", "Chronic sinusitis with nasal polyps", 50000, 100000, 1, 2, 20, 55, None),
    ("Lumbar microdiscectomy", "Lumbar disc prolapse with sciatica", 150000, 280000, 3, 4, 30, 60, None),
    ("Stapler haemorrhoidectomy", "Grade III haemorrhoids", 45000, 90000, 1, 2, 30, 65, None),
    ("Medical management of acute gastroenteritis", "Acute gastroenteritis with dehydration", 25000, 60000, 2, 3, 18, 70, None),
    ("Laparoscopic ovarian cystectomy", "Ovarian cyst", 70000, 130000, 2, 3, 22, 45, "F"),
    ("Tonsillectomy", "Chronic tonsillitis", 35000, 70000, 1, 2, 18, 35, None),
    ("Medical management of typhoid fever", "Enteric (typhoid) fever", 30000, 80000, 3, 5, 18, 55, None),
    ("Arthroscopic ACL reconstruction", "Anterior cruciate ligament tear", 120000, 220000, 2, 3, 20, 45, None),
    ("Transurethral resection of prostate (TURP)", "Benign prostatic hyperplasia", 80000, 150000, 3, 4, 58, 78, "M"),
]
CARDIAC = [
    ("Coronary angioplasty with drug-eluting stent", "Single-vessel coronary artery disease", 180000, 350000, 2, 4, 45, 75, None),
    ("Primary angioplasty with stent", "Acute ST-elevation myocardial infarction", 180000, 350000, 3, 5, 42, 75, None),
    ("Coronary artery bypass grafting (CABG)", "Triple-vessel coronary artery disease", 300000, 550000, 7, 10, 50, 75, None),
    ("Permanent pacemaker implantation (dual chamber)", "Complete heart block", 250000, 450000, 3, 4, 60, 82, None),
    ("Mitral valve replacement", "Rheumatic mitral stenosis", 350000, 600000, 7, 10, 40, 65, None),
]
# Cardiac documents this insurer insists on; the first is the one most often missing.
CARDIAC_DOCS = {
    "Coronary angioplasty with drug-eluting stent": ["Coronary angiogram report and CD", "Stent invoice with sticker", "ECG report", "2D echo report", "Cardiologist's indication note"],
    "Primary angioplasty with stent": ["Coronary angiogram report and CD", "Stent invoice with sticker", "ECG report", "2D echo report", "Cardiologist's indication note"],
    "Coronary artery bypass grafting (CABG)": ["Coronary angiogram report and CD", "2D echo report", "ECG report", "Cardiologist's indication note"],
    "Permanent pacemaker implantation (dual chamber)": ["Holter and ECG report", "Pacemaker invoice with sticker", "2D echo report", "Cardiologist's indication note"],
    "Mitral valve replacement": ["Coronary angiogram report and CD", "2D echo report", "Valve invoice with sticker", "Cardiologist's indication note"],
}
# pre-existing condition, then a catalogue row for a procedure related to it
PED = [
    ("Type 2 diabetes mellitus", ("Surgical debridement of diabetic foot ulcer", "Diabetic foot ulcer", 60000, 150000, 4, 7, 45, 72, None)),
    ("Type 2 diabetes mellitus", ("Vitrectomy for diabetic retinopathy", "Proliferative diabetic retinopathy", 70000, 140000, 1, 2, 48, 70, None)),
    ("Hypertension", ("ICU management of hypertensive emergency", "Hypertensive emergency", 50000, 120000, 3, 5, 45, 75, None)),
    ("Bronchial asthma", ("Medical management of acute severe asthma", "Acute severe asthma", 35000, 90000, 3, 4, 22, 60, None)),
    ("Multinodular goitre", ("Total thyroidectomy", "Multinodular goitre with compressive symptoms", 80000, 160000, 3, 3, 30, 60, None)),
    ("Rheumatoid arthritis", ("Total knee replacement for rheumatoid arthritis", "Rheumatoid arthritis with knee joint destruction", 180000, 320000, 4, 6, 45, 70, None)),
    ("Chronic kidney disease", ("AV fistula creation for dialysis access", "Chronic kidney disease stage 5", 50000, 110000, 2, 2, 40, 70, None)),
    ("Recurrent kidney stones", ("Percutaneous nephrolithotomy (PCNL)", "Recurrent renal calculus", 90000, 170000, 3, 4, 30, 60, None)),
    ("Chronic obstructive pulmonary disease (COPD)", ("Medical management of acute COPD exacerbation", "Acute exacerbation of COPD", 45000, 110000, 4, 6, 50, 75, None)),
]
PROCEDURE_RANGE = {row[0]: (row[2], row[3]) for row in GENERAL + CARDIAC + [p[1] for p in PED]}
CARDIAC_PROCEDURES = {row[0] for row in CARDIAC}

CASHLESS_DOCS = [
    "Pre-authorisation request form", "Treating doctor's admission note", "Policy e-card and photo ID",
    "Investigation reports", "Discharge summary", "Final bill with break-up",
]
REIMBURSEMENT_DOCS = [
    "Reimbursement claim form (Part A and Part B)", "Discharge summary",
    "Final bill with break-up and payment receipts", "Investigation reports",
    "Pharmacy bills with prescriptions", "Policy copy and photo ID", "Cancelled cheque and KYC documents",
]

# region-coherent names: (male first names, female first names, surnames)
NAME_POOLS = [
    (["Rajesh", "Amit", "Sunil", "Manoj", "Alok", "Deepak"], ["Sunita", "Pooja", "Neha", "Kavita", "Rekha", "Anjali"], ["Sharma", "Verma", "Gupta", "Mishra", "Agarwal", "Tiwari"]),
    (["Gurpreet", "Harjit", "Manpreet", "Jaspal"], ["Simran", "Harleen", "Navneet", "Amrit"], ["Singh Sandhu", "Kaur Gill", "Dhillon", "Bajwa"]),
    (["Karthik", "Suresh", "Venkatesh", "Ganesh", "Arun"], ["Lakshmi", "Meenakshi", "Revathi", "Priya", "Kamala"], ["Iyer", "Subramanian", "Krishnan", "Raman", "Natarajan"]),
    (["Srinivas", "Ravi", "Kiran", "Naveen"], ["Padma", "Swathi", "Bhavani", "Sravani"], ["Reddy", "Rao", "Naidu", "Chowdary"]),
    (["Anil", "Biju", "Sreejith", "Vinod"], ["Asha", "Deepa", "Sindhu", "Bindu"], ["Nair", "Menon", "Pillai", "Kurup"]),
    (["Prakash", "Mahesh", "Girish", "Santosh"], ["Shobha", "Vidya", "Roopa", "Sahana"], ["Gowda", "Hegde", "Shetty", "Kamath"]),
    (["Sachin", "Nitin", "Mandar", "Ajay", "Sandeep"], ["Vaishali", "Smita", "Madhuri", "Ashwini", "Sneha"], ["Deshmukh", "Kulkarni", "Patil", "Joshi", "Bhosale"]),
    (["Jignesh", "Hardik", "Ketan", "Paresh"], ["Hetal", "Nisha", "Falguni", "Bhavna"], ["Patel", "Shah", "Mehta", "Desai"]),
    (["Subrata", "Arindam", "Debashish", "Sourav"], ["Moumita", "Ananya", "Sharmila", "Rituparna"], ["Banerjee", "Chatterjee", "Mukherjee", "Ghosh", "Das"]),
    (["Imran", "Salman", "Farhan", "Irfan"], ["Ayesha", "Farzana", "Shabnam", "Nasreen"], ["Khan", "Sheikh", "Ansari", "Siddiqui"]),
    (["Joseph", "Anthony", "Thomas", "Francis"], ["Maria", "Rosy", "Sherly", "Anita"], ["D'Souza", "Fernandes", "Mathew", "Pereira"]),
]

SLOW_QUERIES = [
    "indoor case papers and nursing charts",
    "an itemised break-up of pharmacy and consumables",
    "previous consultation records and first prescription for this ailment",
    "a clarification from the treating doctor on the length of stay",
    "KYC documents and a cancelled cheque of the proposer",
    "the implant or consumables invoices with stickers",
    "a medical necessity note for the investigations done",
]
ROOM_FIXES = [
    "a hospital letter certifying that no room of the eligible category was available at admission",
    "an appeal with the itemised bill and the hospital tariff showing doctor, OT and nursing charges are the same across room categories",
]

# ---------------------------------------------------------------- helpers


def rs(amount):
    """Format with Indian digit grouping: 125000 -> 'Rs 1,25,000'."""
    s = str(int(amount))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join([head] + groups + [tail])
    return f"Rs {s}"


def months_between(start, end):
    return (end.year - start.year) * 12 + (end.month - start.month) - (1 if end.day < start.day else 0)


def policy_start_for(rng, admission, age_months):
    """A start date exactly `age_months` completed months before admission."""
    total = admission.year * 12 + (admission.month - 1) - age_months
    start = date(total // 12, total % 12 + 1, rng.randint(1, min(admission.day, 28)))
    assert months_between(start, admission) == age_months
    return start


def room_category(rate):
    if rate < 3500:
        return "General ward"
    if rate < 6000:
        return "Twin-sharing room"
    if rate < 10000:
        return "Single private room"
    if rate < 16000:
        return "Deluxe room"
    return "Suite"


def round500(x):
    return max(1500, int(round(x / 500.0)) * 500)


def make_names(rng, count):
    """Unique full names, generated in code. Returns [(name, gender), ...]."""
    names = set()
    out = []
    while len(out) < count:
        males, females, surnames = rng.choice(NAME_POOLS)
        gender = rng.choice("MF")
        name = f"{rng.choice(males if gender == 'M' else females)} {rng.choice(surnames)}"
        if name not in names:
            names.add(name)
            out.append((name, gender))
    return out


def take_name(names, gender):
    """Pop the next unused name, matching gender when the procedure needs one."""
    for i, (name, g) in enumerate(names):
        if gender is None or g == gender:
            names.pop(i)
            return name
    raise RuntimeError("ran out of names")


# ---------------------------------------------------------------- claim builder


def build_claim(rng, names, claim_id, insurer_key, scenario, claim_type, admission,
                resolved=True, row=None, policy_age=None, angiogram_missing=False):
    """Build one claim with every fact computed here. `scenario` is a pattern name or 'clean'."""
    insurer, tpa = INSURERS[insurer_key]
    ped_condition = waiting = None

    # procedure
    ped_related = scenario == "ped_waiting" or (scenario == "clean" and insurer_key == "ped_waiting" and rng.random() < 0.34)
    if row is None:
        if ped_related:
            ped_condition, row = rng.choice(PED)
        elif insurer_key == "cardiac_docs" and (scenario == "cardiac_docs" or rng.random() < 0.67):
            row = rng.choice(CARDIAC)
        elif scenario == "room_rent":
            # bills large enough that an over-cap room is a believable share of the total
            row = rng.choice([r for r in GENERAL if r[2] >= 60000])
        else:
            row = rng.choice(GENERAL)
    elif ped_related:
        ped_condition = next(cond for cond, r in PED if r[0] == row[0])
    procedure, diagnosis, lo, hi, los_lo, los_hi, age_lo, age_hi, gender = row
    amount = rng.randrange(lo, hi + 1, 50)
    stay = rng.randint(los_lo, los_hi)
    age = rng.randint(age_lo, age_hi)

    # policy
    if age >= 60:
        policy_type = rng.choice(["Senior citizen policy", "Senior citizen policy", "Family floater", "Individual health policy"])
    else:
        policy_type = rng.choice(["Individual health policy", "Family floater", "Group corporate policy", "Family floater with top-up"])
    if ped_condition:
        waiting = rng.choice([24, 36, 48])
        if policy_age is None:
            policy_age = rng.randint(5, waiting - 3) if scenario == "ped_waiting" else rng.randint(waiting + 2, waiting + 40)
    elif policy_age is None:
        policy_age = rng.randint(7, 96)
    policy_start = policy_start_for(rng, admission, policy_age)

    # sum insured and room
    affordable = [s for s in SUM_INSURED_OPTIONS if s >= amount * 1.2]
    sum_insured = affordable[0] if scenario == "room_rent" else rng.choice(affordable[:3])
    cap = sum_insured * ROOM_RENT_CAP_PERCENT // 100 if insurer_key == "room_rent" else None
    if scenario == "room_rent":
        rate = round500(cap * rng.uniform(1.4, 2.0))
        if rate <= cap:
            rate = cap + 500
    else:
        ceiling = min(12000, 0.3 * amount / stay)  # room charges stay a sensible share of the bill
        if cap is not None:
            rate = min(cap, round500(min(cap * rng.uniform(0.6, 1.0), ceiling)))
        else:
            rate = round500(rng.uniform(min(2000, ceiling), ceiling))
    room_charges = rate * stay
    assert room_charges <= 0.5 * amount, (claim_id, rate, stay, amount)

    # documents
    docs = list(CASHLESS_DOCS if claim_type == CLAIM_TYPES[0] else REIMBURSEMENT_DOCS)
    missing_document = None
    if procedure in CARDIAC_PROCEDURES:
        cardiac_docs = list(CARDIAC_DOCS[procedure])
        if scenario == "cardiac_docs":
            missing_document = cardiac_docs[0] if (angiogram_missing or rng.random() < 0.6) else rng.choice(cardiac_docs[1:])
            cardiac_docs.remove(missing_document)
        docs += cardiac_docs

    # notes: facts the desk knows up front
    notes = [
        f"Admitted on {admission.isoformat()} for {stay} day{'s' if stay > 1 else ''} in a {room_category(rate)} at {rs(rate)} per day.",
        f"Sum insured {rs(sum_insured)}. Policy started on {policy_start.isoformat()}, {policy_age} months before admission.",
    ]
    if cap is not None:
        notes.append(f"The policy caps room rent at {ROOM_RENT_CAP_PERCENT}% of sum insured, i.e. {rs(cap)} per day.")
    if ped_condition:
        notes.append(f"The patient has {ped_condition}, diagnosed before the policy started; the policy's "
                     f"pre-existing disease waiting period is {waiting} months.")

    claim = {
        "claim_id": claim_id,
        "patient_name": take_name(names, gender),
        "patient_age": age,
        "insurer": insurer,
        "tpa": tpa,
        "claim_type": claim_type,
        "policy_type": policy_type,
        "policy_start_date": policy_start.isoformat(),
        "admission_date": admission.isoformat(),
        "policy_age_months": policy_age,
        "sum_insured": sum_insured,
        "diagnosis": diagnosis,
        "procedure": procedure,
        "amount": amount,
        "length_of_stay_days": stay,
        "room_category": room_category(rate),
        "room_rent_per_day": rate,
        "room_rent_cap_per_day": cap,
        "documents_attached": docs,
        "notes": " ".join(notes),
    }
    # facts used only while generating (stripped before writing)
    claim["_scenario"] = scenario
    claim["_resolved"] = resolved
    claim["_missing_document"] = missing_document
    claim["_ped_condition"] = ped_condition
    claim["_waiting"] = waiting
    return claim


def add_outcome(rng, claim):
    """Compute first-pass deduction, final payout and patient share. paid + share == amount."""
    scenario, resolved, amount = claim["_scenario"], claim["_resolved"], claim["amount"]
    cashless = claim["claim_type"] == CLAIM_TYPES[0]
    facts = {}  # what the LLM is told

    if scenario == "clean":
        outcome, deduction, final_deduction = "approved", 0, 0
        days = rng.randint(10, 20) if claim["insurer"] == INSURERS["slow_lenient"][0] else (rng.randint(1, 3) if cashless else rng.randint(7, 15))
        result = f"Approved in full: insurer paid {rs(amount)}, patient paid nothing. Settled in {days} days."

    elif scenario == "slow_lenient":
        outcome, deduction, final_deduction = "approved_after_query", 0, 0
        days = rng.randint(14, 35)
        facts = {"query_raised_for": rng.choice(SLOW_QUERIES), "days_taken": days}
        result = f"Approved after query: insurer paid {rs(amount)}, patient paid nothing. Settled in {days} days."

    elif scenario == "room_rent":
        outcome = "partially_approved"
        rate, cap, stay = claim["room_rent_per_day"], claim["room_rent_cap_per_day"], claim["length_of_stay_days"]
        room_difference = (rate - cap) * stay
        associated = round((amount - rate * stay) * (1 - EXEMPT_SHARE))
        deduction = room_difference + round(associated * (1 - cap / rate))
        claim["associated_charges"] = associated
        days = rng.randint(8, 25)
        facts = {
            "room_rent_cap_per_day": rs(cap), "actual_room_rent_per_day": rs(rate), "days_in_room": stay,
            "room_rent_difference_total": rs(room_difference),
            "associated_charges_scaled_down": rs(associated),
            "proportionate_deduction_applied": rs(deduction),
        }
        if resolved:
            final_deduction = room_difference
            facts["fix_that_worked"] = rng.choice(ROOM_FIXES)
            facts["result_of_fix"] = (f"TPA reversed the deduction on associated charges; only the room rent "
                                      f"difference of {rs(room_difference)} remained deducted")
            result = (f"Deduction reduced from {rs(deduction)} to {rs(final_deduction)}: insurer paid "
                      f"{rs(amount - final_deduction)}, patient paid {rs(final_deduction)}. Settled in {days} days.")
        else:
            final_deduction = deduction
            facts["fix_tried"] = "an appeal against the proportionate deduction"
            facts["result_of_fix"] = "rejected, because the patient had signed consent for the higher room category"
            result = (f"Deduction of {rs(deduction)} stood: insurer paid {rs(amount - deduction)}, "
                      f"patient paid {rs(deduction)}. Settled in {days} days.")

    else:  # cardiac_docs or ped_waiting: denied at first pass
        outcome, deduction = "denied", amount
        days = rng.randint(12, 30)
        if scenario == "cardiac_docs":
            facts = {"missing_document": claim["_missing_document"]}
            if resolved:
                facts["fix_that_worked"] = f"obtained the {claim['_missing_document']} and resubmitted the claim"
            else:
                facts["fix_tried"] = (f"tried to obtain the {claim['_missing_document']}, but it could not be "
                                      "produced within the TPA's deadline")
        else:
            facts = {"pre_existing_condition": claim["_ped_condition"], "waiting_period_months": claim["_waiting"],
                     "policy_age_months": claim["policy_age_months"]}
            if resolved:
                prior = rng.randint(claim["_waiting"], claim["_waiting"] + 36)
                facts["fix_that_worked"] = (f"submitted a portability certificate showing {prior} months of "
                                            "continuous coverage with the previous insurer, so the waiting period counted as served")
            else:
                facts["fix_tried"] = ("an appeal with the treating doctor's certificate; rejected because the "
                                      "ailment arises directly from the pre-existing condition")
        if resolved:
            final_deduction = 0
            result = (f"Denial overturned on resubmission: insurer paid {rs(amount)}, patient paid nothing. "
                      f"Settled in {days} days.")
        else:
            final_deduction = amount
            result = f"Denial stood: insurer paid nothing, patient paid {rs(amount)}. Closed after {days} days."

    claim.update({
        "outcome": outcome,
        "first_pass_deduction": deduction,
        "amount_paid": amount - final_deduction,
        "patient_share": final_deduction,
        "days_to_settle": days,
        "denial_reason": None,
        "fix_applied": None,
        "final_result": result,
        "pattern": scenario,
    })
    claim["_facts"] = facts


def build_past(rng, names):
    plan = []
    for key in INSURERS:
        # 9 pattern claims + 6 clean approvals per insurer = 60 total, 24 clean (40%)
        unresolved = 6 if key == "ped_waiting" else 3  # waiting-period denials mostly stand
        for i in range(9):
            plan.append((key, key, key == "slow_lenient" or i >= unresolved))
        plan += [(key, "clean", True)] * 6
    rng.shuffle(plan)
    start, span = date(2025, 1, 6), 680
    claims = []
    for n, (key, scenario, resolved) in enumerate(plan):
        claim = build_claim(rng, names, f"CLM-{1001 + n}", key, scenario, CLAIM_TYPES[n % 2],
                            start + timedelta(days=rng.randint(0, span)), resolved=resolved)
        add_outcome(rng, claim)
        claims.append(claim)
    return claims


def build_demo(rng, names):
    """Five new claims, one per pattern plus one that should be approved cleanly."""
    general = {row[0]: row for row in GENERAL}
    cardiac = {row[0]: row for row in CARDIAC}
    plan = [
        ("room_rent", "room_rent", general["Laparoscopic cholecystectomy"], {}),
        ("cardiac_docs", "cardiac_docs", cardiac["Coronary angioplasty with drug-eluting stent"], {"angiogram_missing": True}),
        # one clear case: diabetes, a procedure caused by it, policy younger than the waiting period
        ("ped_waiting", "ped_waiting", PED[0][1], {"policy_age": 14}),
        ("slow_lenient", "slow_lenient", general["Laparoscopic inguinal hernia mesh repair"], {}),
        ("cardiac_docs", "clean", cardiac["Coronary artery bypass grafting (CABG)"], {}),
    ]
    claims = []
    for n, (key, scenario, row, extra) in enumerate(plan):
        claim = build_claim(rng, names, f"CLM-{2001 + n}", key, scenario, CLAIM_TYPES[n % 2],
                            date(2026, 12, 10) + timedelta(days=n), row=row, **extra)
        claim["expected_pattern"] = scenario  # held-out label; not shown to the agent
        claims.append(claim)
    return claims


def build_implant_demo(names):
    """Two demo claims for a pattern that is NOT in memory: Vatsalya denying a joint replacement
    because the implant invoice and sticker are missing. CLM-2006 is logged live in the demo;
    CLM-2007 has the same gap. Own random stream, so the other claims stay byte-for-byte the same.
    """
    rng = random.Random(SEED + 2006)
    general = {row[0]: row for row in GENERAL}
    plan = [("CLM-2006", "Total knee replacement (unilateral)", "knee", date(2026, 12, 15)),
            ("CLM-2007", "Total hip replacement", "hip", date(2026, 12, 16))]
    claims = []
    for claim_id, procedure, joint, admission in plan:
        claim = build_claim(rng, names, claim_id, "slow_lenient", "clean", CLAIM_TYPES[0], admission,
                            row=general[procedure])
        implant_cost = int(round(claim["amount"] * rng.uniform(0.35, 0.45), -2))
        claim["notes"] += (f" The bill includes a {joint} implant costing {rs(implant_cost)}; "
                           "the implant invoice and implant sticker are not among the attached documents.")
        claim["expected_pattern"] = "implant_docs"  # not in memory until CLM-2006's denial is logged
        claims.append(claim)
    return claims


# A cardiac device procedure used only by CLM-2009. It is kept out of CARDIAC so that the random
# choices behind every other claim (past, demo and held-out) stay exactly as they were.
ICD_ROW = ("Implantable cardioverter defibrillator (ICD) implantation",
           "Recurrent ventricular tachycardia", 350000, 600000, 3, 5, 45, 75, None)
ICD_DOCS = ["Holter and ECG report", "ICD invoice with sticker", "2D echo report", "Cardiologist's indication note"]
PROCEDURE_RANGE[ICD_ROW[0]] = (ICD_ROW[2], ICD_ROW[3])


def build_lesson_demo(names):
    """Three demo claims for learning from a wrong prediction: Dhruvtara cardiac device claims with the
    2D echo report missing. CLM-2008 (pacemaker) is reviewed, then logged as denied in the demo;
    CLM-2009 (ICD) and CLM-2010 (a second pacemaker claim, another patient) have the same gap.
    The notes do not mention the gap. Own random stream; CLM-2010 is built last so the others stay the same.
    """
    rng = random.Random(SEED + 2008)
    cardiac = {row[0]: row for row in CARDIAC}
    plan = [("CLM-2008", cardiac["Permanent pacemaker implantation (dual chamber)"], date(2026, 12, 17)),
            ("CLM-2009", ICD_ROW, date(2026, 12, 18)),
            ("CLM-2010", cardiac["Permanent pacemaker implantation (dual chamber)"], date(2026, 12, 19))]
    claims = []
    for claim_id, row, admission in plan:
        claim = build_claim(rng, names, claim_id, "cardiac_docs", "clean", CLAIM_TYPES[0], admission, row=row)
        if row is ICD_ROW:
            claim["documents_attached"] += ICD_DOCS  # build_claim only adds documents for CARDIAC procedures
        claim["documents_attached"] = [d for d in claim["documents_attached"] if d != "2D echo report"]
        claim["expected_pattern"] = "lesson_docs"
        claims.append(claim)
    return claims


# ---------------------------------------------------------------- Groq: wording only

SYSTEM_PROMPT = """You write two short text fields for synthetic health insurance claim records at a private hospital in India. Everything is fictional.

You get a JSON list of claims. Each has fixed facts that were computed already. Return a JSON object {"claims": [...]} with one entry per claim: {"claim_id", "denial_reason", "fix_applied"}.

- denial_reason: 1-2 sentences, what the TPA or insurer communicated (a deduction, a denial, or a query), using the facts given.
- fix_applied: 1-2 sentences, what the hospital billing desk did in response and what came of it, using the "fix_that_worked" or "fix_tried" and "result_of_fix" facts.

Hard rules:
- Use every rupee amount exactly as written in the facts (e.g. "Rs 1,25,000"). Never write any other rupee amount, never recompute, round, convert to lakhs or add figures of your own.
- Do not contradict or add to the facts (no new dates, documents, conditions or percentages).
- Indian conventions only (TPA, cashless, reimbursement, pre-authorisation, IRDAI). No US conventions: no CMS-1500, CPT, Medicare, dollars, copay.
- Vary the sentence structure between claims."""

RUPEE_RE = re.compile(r"(?:Rs\.?|₹|INR)\s*([\d,]+)")


def rupee_figures(text):
    return {int(m.replace(",", "")) for m in RUPEE_RE.findall(text or "") if m.replace(",", "")}


def allowed_figures(claim):
    """Every rupee figure that may legitimately appear in this claim's text."""
    rate, cap, stay = claim["room_rent_per_day"], claim["room_rent_cap_per_day"], claim["length_of_stay_days"]
    figures = {claim["amount"], claim["sum_insured"], rate, rate * stay}
    for key in ["first_pass_deduction", "amount_paid", "patient_share", "associated_charges"]:
        if claim.get(key) is not None:
            figures.add(claim[key])
    if cap:
        figures |= {cap, cap * stay, (rate - cap) * stay}
    if "first_pass_deduction" in claim:
        figures.add(claim["amount"] - claim["first_pass_deduction"])
    return figures


def check_text(claim, reply):
    for key in ["denial_reason", "fix_applied"]:
        text = reply.get(key)
        if not isinstance(text, str) or len(text.strip()) < 20:
            raise ValueError(f"missing {key}")
        stray = rupee_figures(text) - allowed_figures(claim)
        if stray:
            raise ValueError(f"{key} has rupee figures not in the facts: {sorted(stray)}")
        if re.search(r"lakh|crore|\$|CPT|CMS|Medicare", text, flags=re.I):
            raise ValueError(f"{key} uses a banned term")


def call_groq(client, claims, json_mode):
    payload = [{
        "claim_id": c["claim_id"], "insurer": c["insurer"], "tpa": c["tpa"], "claim_type": c["claim_type"],
        "diagnosis": c["diagnosis"], "procedure": c["procedure"], "claimed_amount": rs(c["amount"]),
        "first_pass_outcome": c["outcome"], "facts": c["_facts"],
    } for c in claims]
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)}],
        temperature=0.7,
        max_completion_tokens=3000,
        reasoning_effort="low",
        **kwargs,
    )
    text = response.choices[0].message.content or ""
    if not json_mode:  # plain-text fallback: pull the JSON object out of the reply
        text = text[text.index("{"): text.rindex("}") + 1]
    return [c for c in json.loads(text)["claims"] if isinstance(c, dict)]


def call_with_rate_limit_wait(client, claims, json_mode):
    """Groq's free tier has a tokens-per-minute cap; wait it out instead of failing."""
    for _ in range(6):
        try:
            return call_groq(client, claims, json_mode)
        except Exception as exc:
            if getattr(exc, "status_code", None) not in (413, 429):
                raise
            print(f"    rate limited by Groq, waiting {RATE_LIMIT_WAIT_S}s ...")
            time.sleep(RATE_LIMIT_WAIT_S)
    raise RuntimeError("still rate limited after several waits")


def write_batch(client, claims):
    """JSON mode, one retry, then a plain-text fallback. Only rejected claims are asked for again."""
    good, remaining = {}, list(claims)
    for label, json_mode in [("json mode", True), ("json mode retry", True), ("plain-text fallback", False)]:
        try:
            by_id = {r.get("claim_id"): r for r in call_with_rate_limit_wait(client, remaining, json_mode)}
        except Exception as exc:
            print(f"    {label} failed: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        for c in remaining:
            try:
                reply = by_id.get(c["claim_id"])
                if reply is None:
                    raise ValueError("missing from reply")
                check_text(c, reply)
                good[c["claim_id"]] = {k: reply[k].strip() for k in ["denial_reason", "fix_applied"]}
            except ValueError as exc:
                print(f"    {label}: {c['claim_id']} rejected ({exc})")
        remaining = [c for c in remaining if c["claim_id"] not in good]
        if not remaining:
            return good
    sys.exit(f"Groq failed three times for {[c['claim_id'] for c in remaining]}; nothing written.")


def write_wording(client, claims):
    cache = json.loads(PARTIAL.read_text(encoding="utf-8")) if PARTIAL.exists() else {}
    need = [c for c in claims if c["outcome"] != "approved"]
    for start in range(0, len(need), BATCH_SIZE):
        batch = need[start:start + BATCH_SIZE]
        todo = [c for c in batch if c["claim_id"] not in cache]
        if todo:
            print(f"  wording for {batch[0]['claim_id']} to {batch[-1]['claim_id']} ...")
            cache.update(write_batch(client, todo))
            PARTIAL.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        for c in batch:
            c.update(cache[c["claim_id"]])


# ---------------------------------------------------------------- validation


def validate_all(past, demo):
    """Re-check every claim from the written fields alone. Returns a list of failure strings."""
    failures = []

    def fail(claim, message):
        failures.append(f"{claim['claim_id']}: {message}")

    seen = {}
    for c in past + demo:
        lo, hi = PROCEDURE_RANGE.get(c["procedure"], (None, None))
        if lo is None:
            fail(c, f"unknown procedure {c['procedure']!r}")
        elif not lo <= c["amount"] <= hi:
            fail(c, f"amount {c['amount']} outside range {lo}-{hi} for {c['procedure']}")
        if c["patient_name"] in seen:
            fail(c, f"patient name {c['patient_name']!r} also used by {seen[c['patient_name']]}")
        seen[c["patient_name"]] = c["claim_id"]
        if c["claim_type"] == "Reimbursement" and any(re.search(r"pre-?auth", d, flags=re.I) for d in c["documents_attached"]):
            fail(c, "reimbursement claim lists a pre-authorisation form")
        age = months_between(date.fromisoformat(c["policy_start_date"]), date.fromisoformat(c["admission_date"]))
        if age != c["policy_age_months"]:
            fail(c, f"policy_age_months {c['policy_age_months']} but dates give {age}")
        if f"{c['policy_age_months']} months before admission" not in c["notes"] or c["policy_start_date"] not in c["notes"]:
            fail(c, "notes do not state the computed policy start date and age")
        if c["procedure"] in CARDIAC_PROCEDURES and c["insurer"] != CARDIAC_INSURER:
            fail(c, "cardiac procedure with an insurer other than Dhruvtara")
        if c["room_rent_per_day"] * c["length_of_stay_days"] > c["amount"]:
            fail(c, "room charges exceed the claimed amount")
        if c["amount"] > c["sum_insured"]:
            fail(c, "claimed amount exceeds the sum insured")
        if c.get("expected_pattern") == "implant_docs":
            if c["insurer"] != INSURERS["slow_lenient"][0] or "replacement" not in c["procedure"]:
                fail(c, "implant demo claim must be a Vatsalya joint replacement")
            if any("implant" in d.lower() for d in c["documents_attached"]):
                fail(c, "implant demo claim must not have the implant invoice attached")
        if c.get("expected_pattern") == "lesson_docs":
            if c["insurer"] != CARDIAC_INSURER or not re.search(r"pacemaker|defibrillator", c["procedure"], re.I):
                fail(c, "lesson demo claim must be a Dhruvtara cardiac device claim")
            if any("echo" in d.lower() for d in c["documents_attached"]) or "echo" in c["notes"].lower():
                fail(c, "lesson demo claim must not have the 2D echo report attached or mentioned in notes")

    for c in past:
        amount, paid, share, deduction = c["amount"], c["amount_paid"], c["patient_share"], c["first_pass_deduction"]
        if paid + share != amount or paid < 0 or share < 0:
            fail(c, f"paid {paid} + patient share {share} != claimed {amount}")
        if c["outcome"] in ("approved", "approved_after_query") and (deduction or share):
            fail(c, "approved claim has a deduction or patient share")
        if c["outcome"] == "denied" and (deduction != amount or share not in (0, amount)):
            fail(c, "denied claim amounts are inconsistent")
        if c["outcome"] == "partially_approved":
            rate, cap, stay = c["room_rent_per_day"], c["room_rent_cap_per_day"], c["length_of_stay_days"]
            expected = (rate - cap) * stay + round(c["associated_charges"] * (1 - cap / rate))
            if rate <= cap:
                fail(c, "room rent deduction but rent is within the cap")
            if deduction != expected:
                fail(c, f"proportionate deduction {deduction} != {expected} derived from rate and cap")
            if share not in (deduction, (rate - cap) * stay):
                fail(c, "patient share is neither the full deduction nor the room rent difference")
        elif c["room_rent_cap_per_day"] and c["room_rent_per_day"] > c["room_rent_cap_per_day"]:
            fail(c, "room rent above cap on a claim with no room rent deduction")
        for key in ["final_result", "denial_reason", "fix_applied"]:
            stray = rupee_figures(c[key]) - allowed_figures(c)
            if stray:
                fail(c, f"{key} has rupee figures that do not match the claim: {sorted(stray)}")
        if rs(paid) not in c["final_result"] and paid:
            fail(c, "final_result does not state the amount paid")
        if (c["outcome"] == "approved") != (c["denial_reason"] is None and c["fix_applied"] is None):
            fail(c, "denial_reason/fix_applied presence does not match outcome")
        if c["pattern"] == "ped_waiting" and "waiting period is" not in c["notes"]:
            fail(c, "waiting-period claim without the waiting period in notes")

    if re.search(r"\$|CMS-1500|\bCPT\b|Medicare|Medicaid", json.dumps(past + demo, ensure_ascii=False)):
        failures.append("US convention term found in the data")
    return failures


# ---------------------------------------------------------------- main

INTERNAL = ("_scenario", "_resolved", "_missing_document", "_ped_condition", "_waiting", "_facts")


def strip_internal(claims):
    return [{k: v for k, v in c.items() if k not in INTERNAL} for c in claims]


def main():
    # --demo-only: rebuild demo_claims.json in code, leave claims.json (already seeded) alone, no Groq calls
    demo_only = "--demo-only" in sys.argv
    load_dotenv(DATA_DIR.parent / ".env")
    if not demo_only and not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set in .env")
    rng = random.Random(SEED)
    names = make_names(rng, 400)  # more than needed, so gendered procedures always find a match

    past = build_past(rng, names)
    demo = build_demo(rng, names) + build_implant_demo(names) + build_lesson_demo(names)
    demo = strip_internal(demo)
    if demo_only:
        past = json.loads((DATA_DIR / "claims.json").read_text(encoding="utf-8"))
        print(f"Rebuilt {len(demo)} demo claims in code; claims.json left untouched.")
    else:
        print(f"Built {len(past)} past and {len(demo)} demo claims in code. Asking Groq for wording ...")
        write_wording(Groq(), past)
        past = strip_internal(past)
        (DATA_DIR / "claims.json").write_text(json.dumps(past, ensure_ascii=False, indent=2), encoding="utf-8")
        PARTIAL.unlink(missing_ok=True)
    (DATA_DIR / "demo_claims.json").write_text(json.dumps(demo, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'Kept' if demo_only else 'Wrote'} {len(past)} past claims in data/claims.json")
    counts = {}
    for c in past:
        counts[c["pattern"]] = counts.get(c["pattern"], 0) + 1
    for pattern, n in sorted(counts.items()):
        print(f"  {pattern:13} {n}")
    print(f"Wrote {len(demo)} demo claims to data/demo_claims.json")

    failures = validate_all(past, demo)
    print(f"\nValidation of {len(past) + len(demo)} claims: "
          "amounts reconcile, amount within procedure range, unique names, no pre-auth form on "
          "reimbursement, policy age matches dates, cardiac only with Dhruvtara, rupee figures in text match.")
    if failures:
        print(f"FAILED: {len(failures)} problem(s)")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("PASSED: 0 failures")


if __name__ == "__main__":
    main()
