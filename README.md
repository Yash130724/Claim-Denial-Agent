# Claim Denial Agent

A pre-submission check for a hospital billing desk. Before a health insurance claim goes out, the agent compares it with what happened to past claims at the same insurer and reports the risk, the likely reasons, the fixes that worked before, and the past claims it is relying on. When the insurer's decision comes back, the desk logs it and the next review uses it.

Built for HackwithHyderabad 4.0. **All data is synthetic**: the insurers, TPAs, patients and claims are fictional and were generated for this project.

## The problem

Indian hospitals lose money and time to claim denials that repeat. Each insurer and TPA has its own habits: one applies proportionate deductions when room rent crosses the policy cap, another rejects cardiac claims that lack the angiogram report, another enforces pre-existing disease waiting periods strictly. That knowledge lives in the heads of experienced billing staff. A new claim is submitted, denied for a reason the desk has seen ten times, and fixed only afterwards.

A language model on its own does not help much, because it has never seen this hospital's history. The agent's answers come from memory of this hospital's own claims, and every reason it gives must point to a past claim.

## Demo walkthrough

Start the app with `python server.py` and open http://localhost:8000. Each review uses one Groq request (see Limitations).

1. **Starting state.** The top bar shows "Learned from 60 claims" and the held-out test line. The right panel shows what memory knows about the selected insurer.
2. **Memory off, then on.** Load `CLM-2002` (Dhruvtara, angioplasty). With "Use memory" off, the review is generic and cites nothing. Turn memory on and review again: high risk, the missing coronary angiogram report is named, and past Dhruvtara denials are cited.
3. **It does not just flag the insurer.** Load `CLM-2005` (Dhruvtara, bypass surgery with every document attached). The review is low risk, citing a past approval.
4. **Teach it something new.** Load `CLM-2007` (Vatsalya, hip replacement, implant invoice missing) and review it: medium risk. Then load `CLM-2006` (Vatsalya, knee replacement, same gap) and choose "Log the insurer's decision" and save it as Denied, with the reason "implant invoice and sticker not attached". The counter goes to 61 and the outcome appears under "Recently learned".
5. **It learned.** Review `CLM-2007` again: high risk, citing `CLM-2006`.

Afterwards choose "Reset demo" in the header, or run `python reset_demo.py`, to delete the logged demo claims and return the bank to 60.

## Architecture

```
        Web page (static/index.html)
                    |
        FastAPI server (server.py)
                    |
              agent.py
     review_claim / log_outcome / insurer_summary
          |                          |
   Hindsight Cloud                  Groq
   bank "city-hospital"       formats the final JSON only
   retain, recall, reflect
```

A review with memory on runs in four steps:

1. **Recall** past claims for the same insurer (tag filter), with a query built from the procedure, diagnosis, claim type, room rate and policy age.
2. **Group** the recalled facts by claim ID, mark each claim denied, partially approved or approved, and keep at most eight: denials first, then approvals as contrast. The claim under review is never included.
3. **Reflect** over memory with the claim's details to get the reasoning.
4. **Format** with Groq into JSON: `risk_level`, `likely_reasons`, `fixes`, `missing_items`, `cited_claims`. A likely reason that no recalled claim backs is dropped, and claim IDs that were not recalled are removed.

With memory off, steps 1 to 3 are skipped and Groq sees only the claim.

| File | Purpose |
|---|---|
| `agent.py` | `review_claim`, `log_outcome`, `insurer_summary`, `recent_outcomes` |
| `server.py` | FastAPI server: the API routes below, and serves the web page |
| `static/index.html` | Web front end: one page, Tailwind from the CDN, plain JavaScript |
| `app.py` | Earlier Streamlit front end, kept as a fallback (`streamlit run app.py`) |
| `data/sample_review.json` | Saved review used by sample mode |
| `data/generate.py` | Builds the synthetic claims; all money, dates, names and documents are computed in code, Groq writes only the denial and fix wording |
| `data/seed.py` | Retains the 60 past claims into Hindsight |
| `data/claims.json` | 60 past claims with outcomes (seeded) |
| `data/demo_claims.json` | 7 new claims for the demo (not seeded) |
| `eval.py`, `data/eval.json` | Held-out evaluation and its results |
| `test_agent.py` | Runs the first five demo claims with memory on and off |
| `reset_demo.py` | Returns the bank to its 60-claim starting state |
| `spike.py` | First experiment with the Hindsight API |

API routes in `server.py`:

| Route | Purpose |
|---|---|
| `GET /api/claims` | The demo claims |
| `GET /api/stats` | Claim count in the bank and the evaluation summary |
| `POST /api/review` | Body: `claim`, `use_memory`. Returns the review |
| `POST /api/review/stream` | Same review, with progress lines sent as each step starts (the page uses this) |
| `GET /api/insurer/{name}` | Cached insurer summary and the last 3 logged outcomes |
| `POST /api/outcome` | Logs an outcome and returns the new count |
| `POST /api/reset` | Same as `reset_demo.py` |

Opening http://localhost:8000/?sample=1 replays the saved review in `data/sample_review.json` instead of calling the agent, so the page can be shown or worked on without spending Groq requests.

## How Hindsight is used

- **Bank and mission.** One bank per hospital: `city-hospital`. It is created with a mission to prevent claim denials by remembering each claim's insurer, TPA, documents, outcome, denial reason and fix. The same text is set as the retain mission so fact extraction keeps those details.
- **Retain.** Each claim is retained as a short narrative. Four things are attached to every retain:
  - `document_id` is the claim ID, so recalled facts can be cited as a claim, and logging an outcome for the same ID replaces the earlier record.
  - `tags` holds the insurer name, so recall can be limited to one insurer.
  - `timestamp` is the admission date for seeded claims and the current time for logged outcomes.
  - `metadata` holds the outcome (and, for logged outcomes, the reason). It comes back on every recalled fact, so the agent does not have to guess a claim's outcome from wording.
- **Tag-filtered recall.** `recall` is called with `tags=[insurer]` and `tags_match="any_strict"`, so a Dhruvtara review never sees Samudra claims. World and experience facts carry a `document_id` and are used as citations. Observations carry none, so they are not cited.
- **Reflect for reasoning.** `reflect` is asked whether the new claim is likely to be approved, queried, reduced or denied, and is told that a past denial reason applies only if the new claim has the same gap.
- **Reflect for insurer summaries.** One `reflect` call per insurer produces "What we've learned about this insurer": denial patterns, fixes that worked, and what gets approved cleanly. It is cached, and refreshed when an outcome is logged for that insurer.

## Evaluation

`eval.py` builds 15 new claims with the same generator (three per pattern plus three clean ones), does not store them in memory, and reviews each with memory on and off. A review is correct when its risk level matches the pattern the claim was built with: high for the three denial and deduction patterns, medium for the slow insurer, low for clean claims.

| Pattern | Claims | Correct with memory | Correct without memory |
|---|---|---|---|
| Missing cardiac documents | 3 | 2 | 0 |
| Room rent cap | 3 | 3 | 1 |
| Pre-existing waiting period | 3 | 3 | 3 |
| Lenient but slow | 3 | 2 | 0 |
| Clean approval | 3 | 3 | 1 |
| **Total** | **15** | **13** | **5** |

The two misses with memory on:

- **CLM-3001** (Dhruvtara, angioplasty). The 2D echo report was missing. The agent did not notice the absent document and rated the claim low; the correct rating was high.
- **CLM-3015** (Vatsalya, gastroenteritis). The agent rated it high because past Vatsalya claims drew queries for case papers and KYC documents; the correct rating was medium, since Vatsalya pays after queries.

How to read this result:

- The prompts were tuned on the first five demo claims, then this evaluation was run once and nothing was changed in response to it.
- Two small changes were made after the run and it was not repeated: the claim under review is now excluded from its own citations, and the reflect question says so.
- Fifteen claims is a small sample, and the claims come from the same generator as the memory, so the patterns are cleaner than real claims would be.
- The waiting-period claims are rated correctly without memory because the claim itself states the policy age and the waiting period.

## Setup

1. Install Python 3.11 or later, then the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in:
   ```
   HINDSIGHT_API_KEY=...
   HINDSIGHT_BASE_URL=https://api.hindsight.ai
   GROQ_API_KEY=...
   ```
3. Seed memory with the 60 past claims (about three minutes; safe to re-run, it skips claims already stored):
   ```
   python data/seed.py
   ```
4. Start the app:
   ```
   python server.py
   ```
   Then open http://localhost:8000.

`data/claims.json` is already in the repository, so `data/generate.py` only needs to be run to create a different data set. `python data/generate.py --demo-only` rebuilds the demo claims without calling Groq.

## Limitations

- **Synthetic data.** Four fictional insurers with one clear pattern each. Real insurers have many overlapping patterns, and real claims are messier.
- **Risk labels are ours.** "High", "medium" and "low" are defined in the prompt, and the evaluation scores against the pattern each claim was generated with, not against real insurer decisions.
- **Groq free tier.** 100 requests per day per model. The agent falls back from `openai/gpt-oss-120b` to `openai/gpt-oss-20b` when the first runs out; the evaluation was run on the first model.
- **Speed.** A review with memory takes 9 to 16 seconds, most of it the reflect call.
- **Answers vary between runs.** Reflect and the formatting model are not deterministic, so the same claim can get a different wording, and occasionally a different risk level.
- **Missing documents are judged by the model.** The agent has no checklist of required documents per procedure, which is why it missed the absent 2D echo report in CLM-3001.
- **Insurer names must match exactly.** The tag filter is an exact match, and the app offers only the four known insurers.
- **One hospital, no accounts.** There is no login, no audit trail and no per-user data. Patient names are stored in memory; real use would need de-identification and consent.
- **Logged outcomes are trusted.** Whatever the desk types is retained as fact, with no review step.
