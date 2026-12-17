# Claim Denial Agent

A pre-submission check for a hospital billing desk. Before a health insurance claim goes out, the agent compares it with what happened to past claims at the same insurer and reports the risk, the likely reasons, the fixes that worked before, and the past claims it is relying on. When the insurer's decision comes back, the desk logs it and the next review uses it.

Built for HackwithHyderabad 4.0. **All data is synthetic**: the insurers, TPAs, patients and claims are fictional and were generated for this project.

## The problem

Indian hospitals lose money and time to claim denials that repeat. Each insurer and TPA has its own habits: one applies proportionate deductions when room rent crosses the policy cap, another rejects cardiac claims that lack the angiogram report, another enforces pre-existing disease waiting periods strictly. That knowledge lives in the heads of experienced billing staff. A new claim is submitted, denied for a reason the desk has seen ten times, and fixed only afterwards.

A language model on its own does not help much, because it has never seen this hospital's history. The agent's answers come from memory of this hospital's own claims, and every reason it gives must point to a past claim.

## Demo walkthrough

Start the app with `python server.py` and open http://localhost:8000. Each review makes one Claude request.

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
   Hindsight Cloud             Claude API (Groq as fallback)
   bank "city-hospital"        formats the final JSON only
   retain, recall, reflect
```

A review with memory on runs in four steps:

1. **Recall** past claims for the same insurer (tag filter), with a query built from the procedure, diagnosis, claim type, room rate and policy age.
2. **Group** the recalled facts by claim ID, mark each claim denied, partially approved or approved, and keep at most eight: denials first, then approvals as contrast. The claim under review is never included.
3. **Reflect** over memory with the claim's details to get the reasoning.
4. **Format** with Claude into JSON: `risk_level`, `likely_reasons`, `fixes`, `missing_items`, `cited_claims`. A likely reason that no recalled claim backs is dropped, and claim IDs that were not recalled are removed.

With memory off, steps 1 to 3 are skipped and the model sees only the claim.

The formatting step uses the official `anthropic` Python SDK with structured output (a JSON schema), so the answer always has the same shape. The model is Claude Haiku 5.5 (`claude-haiku-5-5`); set `CLAUDE_MODEL` in `.env` to change it. If Claude fails, the agent tries Claude once more, then Groq in JSON mode, then Groq in plain text. If all of those fail, the page shows the recalled claims with no risk rating. The footer of the page names the model that wrote each review. `CLAUDE_WRITER_MODEL` (default `claude-sonnet-5-5`) is defined for later use and nothing calls it yet.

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
| `eval.py` | Held-out evaluation |
| `data/eval_claude.json`, `data/eval.json` | Its results with Claude Haiku 5.5, and the earlier run with Groq |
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

Opening http://localhost:8000/?sample=1 replays the saved review in `data/sample_review.json` instead of calling the agent, so the page can be shown or worked on without making model requests.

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

Results with Claude Haiku 5.5 (`claude-haiku-5-5`), saved in `data/eval_claude.json`. Claude wrote all 30 reviews; the Groq fallback was not used.

| Pattern | Claims | Correct with memory | Correct without memory |
|---|---|---|---|
| Missing cardiac documents | 3 | 2 | 2 |
| Room rent cap | 3 | 3 | 3 |
| Pre-existing waiting period | 3 | 3 | 3 |
| Lenient but slow | 3 | 3 | 1 |
| Clean approval | 3 | 3 | 2 |
| **Total** | **15** | **14** | **11** |

The one miss with memory on:

- **CLM-3001** (Dhruvtara, angioplasty). The 2D echo report was missing. The agent noticed it and listed it as missing, but rated the claim medium (a likely query) instead of high (a likely denial).

The four misses with memory off: CLM-3006 and CLM-3011 were rated high when they should have been medium and low, and CLM-3009 and CLM-3015 were rated low when they should have been high and medium.

How to read this result:

- **The gap is smaller than in the first run.** The same 15 claims were first run on Groq's `openai/gpt-oss-120b` (`data/eval.json`): 13 of 15 with memory and 5 of 15 without. Claude Haiku 5.5 is much better without memory (11 of 15), because the room rent and waiting-period patterns can be worked out from the claim itself. Memory still adds 3 claims, mostly on the slow-but-lenient insurer, which cannot be known without history.
- The second run reused the claims stored in `data/eval.json` (`python eval.py --claims-from data/eval.json --out data/eval_claude.json`); they were not generated again.
- The prompts were tuned on the first five demo claims using the Groq model. They were not changed for Claude, and not changed in response to either run.
- Each configuration was run once. The models are not deterministic, so a repeat could move a score by a claim or two.
- Fifteen claims is a small sample, and the claims come from the same generator as the memory, so the patterns are cleaner than real claims would be.

## Setup

1. Install Python 3.11 or later, then the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in:
   ```
   HINDSIGHT_API_KEY=...
   HINDSIGHT_BASE_URL=https://api.hindsight.ai
   ANTHROPIC_API_KEY=...
   GROQ_API_KEY=...
   ```
   `GROQ_API_KEY` is only used if Claude is unavailable, and by `data/generate.py`.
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
- **The fallback is weaker and limited.** If Claude is unavailable the agent uses Groq's free tier: 100 requests per day per model, falling from `openai/gpt-oss-120b` to `openai/gpt-oss-20b`. Reviews written by the fallback scored lower in the evaluation, and the page footer says when it was used.
- **Speed.** A review with memory took 16.5 seconds on average in the evaluation (6.3 seconds without memory).
- **Answers vary between runs.** Reflect and the formatting model are not deterministic, so the same claim can get a different wording, and occasionally a different risk level.
- **Missing documents are judged by the model.** The agent has no checklist of required documents per procedure, so how seriously it treats a gap such as the absent 2D echo report in CLM-3001 is the model's judgement.
- **Insurer names must match exactly.** The tag filter is an exact match, and the app offers only the four known insurers.
- **One hospital, no accounts.** There is no login, no audit trail and no per-user data. Patient names are stored in memory; real use would need de-identification and consent.
- **Logged outcomes are trusted.** Whatever the desk types is retained as fact, with no review step.
