# Claim Denial Agent

A pre-submission check for a hospital billing desk. Before a health insurance claim goes out, the agent compares it with what happened to past claims at the same insurer and reports the risk, the likely reasons, the fixes that worked before, and the past claims it is relying on. When the insurer's decision comes back, the desk logs it and the next review uses it.

Built for HackwithHyderabad 4.0. **All data is synthetic**: the insurers, TPAs, patients and claims are fictional and were generated for this project.

## Results

All numbers are from 15 held-out synthetic claims (`CLM-4001` to `CLM-4015`) that were never stored in memory, reviewed by Claude Haiku 5.5 and scored by a fixed rule in code. Each mode was run four times. Details are in [Evaluation](#evaluation) and [Learning curve](#learning-curve).

| Claims right, of 15 (mean of 4 runs, range) | With memory | Without memory |
|---|---|---|
| Risk level correct | **13.75** (13 to 14) | **10.75** (9 to 13) |
| Risk level and primary reason both correct | **13.5** (13 to 14) | **8.75** (8 to 9) |

- **Memory makes the answer more consistent, not only more accurate.** Across the four runs, 2 of 15 claims changed their result with memory and 6 of 15 without it.
- **Learning curve** (one run per point): with 0, 10, 20, 40 and 60 past claims in memory, risk level is right on 12, 12, 14, 14 and 14 claims, and risk level plus reason on 9, 11, 13, 14 and 14. The no-memory means are 10.75 and 8.75.
- **One claim is always missed.** `CLM-4013` (Dhruvtara, pacemaker, 2D echo report missing) was wrong in all eight runs and at every point of the curve. The only past denial over that document was on a different type of procedure, so neither the model nor the in-code document check carried it over.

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

6. **It learns from its own mistakes.** Review `CLM-2008` (Dhruvtara, pacemaker, 2D echo report missing): in our run it was rated low. Log it as Denied with the reason "Missing 2D echo report". Because the prediction was wrong, the agent saves a lesson, shown in the "Track record" panel. Review `CLM-2009` (Dhruvtara, ICD implantation) or `CLM-2010` (a second pacemaker claim), which have the same gap: the 2D echo report is listed as missing, with a "Lesson from CLM-2008" chip on the reason.

Afterwards choose "Reset demo" in the header, or run `python reset_demo.py`, to delete the logged demo claims, lessons, appeal results, saved predictions and worklist reviews and return the bank to 60.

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

5. **Check documents in code.** No model is involved in this step. From the recalled claims that this insurer denied or paid short, and that had the same type of procedure, the agent collects the documents their denial facts name. Any of those that the new claim has not attached is listed first under "Missing from this claim", with the past claim IDs that were denied without it, and the risk level is set to high. A pre-authorisation request is never listed as missing on a reimbursement claim.

With memory off, steps 1 to 3 and step 5 are skipped and the model sees only the claim.

The formatting step uses the official `anthropic` Python SDK with structured output (a JSON schema), so the answer always has the same shape. The model is Claude Haiku 5.5 (`claude-haiku-5-5`); set `CLAUDE_MODEL` in `.env` to change it. If Claude fails, the agent tries Claude once more, then Groq in JSON mode, then Groq in plain text. If all of those fail, the page shows the recalled claims with no risk rating. The footer of the page names the model that wrote each review. `CLAUDE_WRITER_MODEL` (default `claude-sonnet-5-5`) writes the appeal and query-reply drafts.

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
| `eval_v2.py`, `data/eval_v2.json` | Held-out evaluation (risk level and primary reason) and its results |
| `eval_v2_repeats.py`, `data/eval_v2_repeats.json` | Three more runs of each mode on the same held-out claims: every run, the mean and the range |
| `curve.py`, `data/curve.json` | Learning curve: the same held-out claims against memories of 0, 10, 20 and 40 claims |
| `curve_v2.py`, `data/curve_v2.json` | The same curve after the cold start rule; reruns only the points the rule affects |
| `tests/` | Unit tests for the rules decided in code (pytest; Hindsight and the LLMs are mocked) |
| `eval.py`, `data/eval_claude.json`, `data/eval.json` | The first held-out set (risk level only) and its two runs |
| `test_agent.py` | Runs the first five demo claims with memory on and off |
| `worklist.py` | Today's worklist: reviews the pending claims, caches the results, sorts the rows and adds up the header figures |
| `data/generate_worklist.py`, `data/worklist_claims.json` | The 12 pending claims of the worklist (CLM-5001 to CLM-5012; not seeded, not in any evaluation) |
| `reset_demo.py` | Returns the bank to its 60-claim starting state and clears the worklist reviews |
| `spike.py` | First experiment with the Hindsight API |

API routes in `server.py`:

| Route | Purpose |
|---|---|
| `GET /api/claims` | The demo claims |
| `GET /api/stats` | Claim count in the bank and the evaluation summary |
| `POST /api/review` | Body: `claim`, `use_memory`. Returns the review |
| `POST /api/review/stream` | Same review, with progress lines sent as each step starts (the page uses this) |
| `GET /api/insurer/{name}` | Cached insurer summary and the last 3 logged outcomes |
| `POST /api/outcome` | Logs an outcome, compares it with the saved prediction, and returns the new count |
| `GET /api/track-record` | Predictions made, outcomes logged, how many matched, the last 3 lessons |
| `POST /api/draft` | Drafts an appeal or query reply, with a recommendation counted from past attempts |
| `POST /api/appeal-result` | Logs how an appeal ended and the approach used |
| `GET /api/worklist` | Today's worklist from the cache: the header figures and one row per pending claim. Runs no reviews |
| `POST /api/worklist/run` | Reviews every pending claim not reviewed yet, three at a time, with one progress line per claim |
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

## Learning from its own predictions

- **Predictions are saved.** Every review made in the page writes its risk level, first reason, missing items, cited claims and model to `data/predictions.json`, by claim ID. The file is runtime state and is git-ignored. The evaluation scripts do not write to it.
- **Outcomes are compared.** When an outcome is logged, it is turned into the risk level it corresponds to (denied or partially approved: high; approved after query: medium; approved: low) and compared with the saved prediction. If the risk level was right, the review's first reason is then checked against the reason the insurer gave, with the same reason-matching rule as `eval_v2.py` (the rule lives once, in `agent.py`). If the insurer's reason fits none of the rule's categories, the reason is not compared.
- **A wrong prediction becomes a lesson.** Wrong means the risk level was wrong, or the risk level was right and the first reason was wrong ("flagged it for X; actual reason: Y"). The lesson is one or two sentences written in code, not by a model, and retained in Hindsight as its own document (`LESSON-<claim ID>`), tagged with the insurer and `lesson`, with the procedure type, procedure group and named documents in metadata.
- **Lessons are used in reviews.** A review recalls the insurer's lessons and passes them to reflect with the past claims. The document check also uses them: a lesson naming a document applies to every related procedure type (all cardiac procedures form one group, joint replacements another), where a plain past denial applies only to the same procedure type.
- **The chip.** A reason shows "Lesson from CLM-X" when the document check applied that lesson to it, or when the reason cites the claim a recalled lesson came from.

Checked once by hand in the page, on Claude Haiku 5.5: `CLM-2008` was rated low; `CLM-2009` was rated high before any lesson, but for a coronary angiogram it guessed was needed, not the 2D echo report; after `CLM-2008` was logged as denied, `CLM-2009` was rated high for the missing 2D echo report with the lesson chip; reset returned the bank to 60 documents with no lessons.

## Appeal and query-reply drafts

Once a denial, deduction or query is logged for a claim, "Draft response" prepares a letter and says how likely it is to work. `agent.draft_response(claim, outcome, insurer_reason)` does this in five steps:

1. **Recall** past claims for the insurer where the billing desk tried a fix, appeal or reply, plus logged appeal results and lessons. Only Hindsight is read, not `data/claims.json`.
2. **Count in code.** A recalled claim counts as a past attempt if its facts show the same kind of reason (the `eval_v2.py` categories) and a fact says the desk tried something. The result (succeeded, partly, failed) is read from the wording of that fact. A logged appeal result is read from its stored metadata instead.
3. **Reflect:** what worked with this insurer for this reason and what did not.
4. **Recommend in code:** "appeal" if more than half of the past attempts succeeded, "unlikely to succeed" if more than half failed, "appeal with caution" otherwise, "no history" with fewer than 2 attempts.
5. **Write** with `CLAUDE_WRITER_MODEL` (Claude Sonnet 5.5): a formal appeal letter, or a short reply for a query. The writer sees the claim, the insurer's decision and the approaches that worked, with claim IDs removed. Rupee amounts are formatted in code with Indian grouping (Rs 2,26,350) and given to the writer as fixed strings. A draft that names another claim ID or a person from another claim, or writes a rupee amount differently, is rejected and written again. Unknowns are square-bracket placeholders. If the writer fails twice, the review model and then Groq are tried.

The panel shows the recommendation, "Worked X times in Y recalled past attempts with this insurer", the past attempts as chips, the enclosures marked attached or still needed from the claim's own documents, and the draft in an editable box. "Log appeal result" stores the approach used and how it ended (`APPEAL-<claim ID>`, tagged with the insurer and `appeal`), and later drafts count it.

Checked once by hand in the page: `CLM-2002` (Dhruvtara, denied for a missing angiogram report) gave "appeal", 5 succeeded in 8 recalled past attempts; `CLM-2003` (Samudra, waiting-period denial) gave "unlikely to succeed", 3 in 9, with the three successes all using a portability certificate; `CLM-2004` (Vatsalya, query for an itemised bill) gave a short reply, 5 in 5.

## Today's worklist

The single-claim view checks one claim at a time. The "Today's worklist" tab checks the whole day's pile and puts the riskiest claims first, so the desk knows where to start.

![Today's worklist](docs/worklist.png)

*Screenshot placeholder: save a capture of the worklist tab as `docs/worklist.png`.*

- **Pending claims.** `data/worklist_claims.json` holds 12 claims (CLM-5001 to CLM-5012) built by `data/generate_worklist.py` with the same generator as the rest of the data: three per insurer, six of them with a gap (two each of room rent above the cap, a cardiac document left out, and a pre-existing disease inside its waiting period), three with nothing wrong, and three for the insurer that pays after queries. They are not seeded into memory and are not used in any evaluation.
- **Run reviews.** The button reviews every pending claim with memory on, three at a time, with a progress bar. Each review is the same `review_claim` call the single-claim view makes, and is saved as a prediction in the same way.
- **Cache.** Results are kept in `data/worklist_cache.json` (git-ignored), so reopening the page shows them without running anything. A review that fails is not cached, and "Run reviews" tries it again. "Reset demo" clears the cache.
- **Header.** Claims pending, how many are high risk, and the rupee total **claimed on high-risk claims**. That figure is the amount at stake, not money saved: a high-risk claim may still be paid in full or in part, and the tool has not measured what fixing a claim recovers.
- **Table.** Sorted by risk (high, medium, low, then not reviewed), larger amounts first within a level: claim ID, patient, insurer, procedure, amount, risk, primary reason and missing documents. Selecting a row opens the claim in the single-claim view with the review already there, where the outcome can be logged or a response drafted.

The sort order and the total are computed in `worklist.py`, not by the model, and are covered by the tests.

## Evaluation

`eval_v2.py` builds 15 new claims with the same generator (CLM-4001 to CLM-4015: three per pattern plus three with nothing wrong), does not store them in memory, and reviews each with memory on and off. Every claim carries two expected values, set by how it was built:

- an expected **risk level**: high for a room rent, missing document or waiting-period problem, medium for the insurer that pays after queries, low when nothing is wrong;
- an expected **primary reason**: room rent, a missing document (and which one), waiting period, insurer query, or none.

Whether a review's reason matches is decided by a fixed rule in code, written in the docstring of `eval_v2.py` before the run: the first reason the review lists is put into a category by keyword, and for a missing document the named document must appear in the review's missing items or first reason. Nobody judged the answers afterwards.

Results with Claude Haiku 5.5 (`claude-haiku-5-5`) over **four runs of each mode**: the original run (`data/eval_v2.json`) and three repeats on the same 15 claims with the same scoring (`eval_v2_repeats.py`, every run saved in `data/eval_v2_repeats.json`). Claude wrote all 120 reviews.

| Claims right, of 15 | With memory | Without memory |
|---|---|---|
| Risk level correct | **mean 13.75** (range 13 to 14) | **mean 10.75** (range 9 to 13) |
| Risk level and primary reason both correct | **mean 13.5** (range 13 to 14) | **mean 8.75** (range 8 to 9) |

| Each run | Run 1 (original) | Run 2 | Run 3 | Run 4 |
|---|---|---|---|---|
| Risk level, with memory | 14 | 14 | 14 | 13 |
| Risk level, without | 10 | 13 | 9 | 11 |
| Risk level and reason, with memory | 14 | 13 | 14 | 13 |
| Risk level and reason, without | 8 | 9 | 9 | 9 |

Claims whose result changed between runs:

- **With memory, 2 of 15.** `CLM-4009` (nothing wrong) was rated low in every run, but one run listed a reason for it. `CLM-4011` (room rent) was rated medium instead of high in one run, with the right reason. `CLM-4013` was wrong in all four.
- **Without memory, 6 of 15.** `CLM-4007`, `CLM-4008`, `CLM-4010` and `CLM-4015` changed risk level from run to run, `CLM-4012` changed its reason, and `CLM-4013` moved between medium and low without ever being right. The risk level score moved by four claims (9 to 13) while the stricter score stayed within one, because the risk level is sometimes right for the wrong reason.
- The lowest with-memory score (13) equals the highest without-memory risk score (13) and is four above the highest without-memory score on risk and reason (9).

Each memory-on repeat rebuilt the four insurer summaries first, so the runs do not share one. All repeats recalled 8 past claims per review, so the cold start rule did not fire. The original run predates that rule.

The per-pattern table below is the first run only.

| What the claim was built with | Claims | Risk, with memory | Risk, without | Risk and reason, with memory | Risk and reason, without |
|---|---|---|---|---|---|
| Room rent above the cap | 3 | 3 | 3 | 3 | 3 |
| Required document missing | 3 | 2 | 2 | 2 | 0 |
| Pre-existing disease waiting period | 3 | 3 | 3 | 3 | 3 |
| Insurer pays after queries | 3 | 3 | 0 | 3 | 0 |
| Nothing wrong | 3 | 3 | 2 | 3 | 2 |

The one miss with memory on:

- **CLM-4013** (Dhruvtara, pacemaker implantation). The 2D echo report was missing. The agent rated the claim low and listed nothing as missing. The in-code document check did not catch it either: the only past Dhruvtara denial over a 2D echo report was on a bypass claim, and the check only carries a denial over to claims with the same type of procedure.

Without memory, the model got the risk level right on two of the three missing-document claims but for the wrong reason (it guessed a waiting period or a room rent limit), and it rated all three "pays after queries" claims wrongly, since that habit cannot be known without history.

How to read this result:

- **The document check did not fire on any of these 15 claims.** In all three missing-document claims, no recalled past claim of the same procedure type had been denied over that document. Two of them were still rated correctly because the model itself noticed the gap. So this result measures memory plus the model, and says nothing about the check. The check was tested separately on the demo claims (see below).
- No prompt was changed for this set, before or after the run. The prompts were tuned earlier on the first five demo claims with a Groq model.
- Four runs is still a small number. The ranges above are what was seen, not confidence intervals.
- Fifteen claims is a small sample, and the claims come from the same generator as the memory, so the patterns are cleaner than real claims would be.
- The room rent and waiting-period claims are rated correctly without memory because the claim's own notes state the cap and the waiting period.

Document check on the demo claims: for `CLM-2002` (angioplasty, no angiogram) it lists the coronary angiogram report with three past Dhruvtara angioplasty denials; for `CLM-2005` (bypass, every document attached) it lists nothing; for `CLM-2007` it lists the implant invoice only after `CLM-2006` has been logged as denied.

Earlier runs, on the first held-out set (CLM-3001 to CLM-3015, risk level only, before the document check existed): 14 of 15 with memory and 11 of 15 without on Claude Haiku 5.5 (`data/eval_claude.json`), and 13 of 15 and 5 of 15 on Groq's `openai/gpt-oss-120b` (`data/eval.json`).

## Learning curve

`curve.py` asks how the score changes with the amount of memory. It sorts the 60 seeded claims by admission date and builds four extra Hindsight banks with the same mission: empty, the earliest 10, the earliest 20 and the earliest 40. The same 15 held-out claims as above (CLM-4001 to CLM-4015, read back from `data/eval_v2.json`, not regenerated) are reviewed against each bank with memory on, on Claude Haiku 5.5, with the same scoring rule and no prompt changes. The 60-claim point and the no-memory line are the existing `eval_v2` results, not run again. The first results are in `data/curve.json`.

The first curve exposed a problem: memory switched on but empty scored below memory switched off. The **cold start rule** was added because of it, and the affected points were run again (`curve_v2.py`, results in `data/curve_v2.json`). The page chart shows the second curve. Both are given here.

### Second curve, with the cold start rule

The rule, in `review_claim`: when fewer than 3 past claims are recalled for the insurer, the claim also gets a general check (the existing no-memory review, prompt unchanged). Its reasons are kept without a backing past claim, labelled "General check, no history with this insurer yet" on the page, and count towards the risk level: the review takes the higher of the two risk levels. Reasons the few recalled claims do support keep their claim ID chips. With 3 or more recalled claims nothing changes: a reason still needs a backing past claim.

`curve_v2.py` first recalls for the 15 claims against each bank, with no LLM call, and reruns a bank only if the rule fires for at least one claim. That was the empty bank (all 15 claims) and the 10-claim bank (11 of 15). At 20 claims the fewest recalled was 3 and at 40 it was 8, so those two points, the 60-claim point and the no-memory line are the first curve's numbers, not run again.

| Claims in memory | 0 | 10 | 20 | 40 | 60 | No memory |
|---|---|---|---|---|---|---|
| Risk level correct (of 15) | 12 | 12 | 14 | 14 | 14 | 10 |
| Risk level and reason correct (of 15) | 9 | 11 | 13 | 14 | 14 | 8 |
| Run again | yes | yes | no | no | no | no |

| What the claim was built with | 0 | 10 | 20 | 40 | 60 |
|---|---|---|---|---|---|
| Room rent above the cap | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| Required document missing | 2 / 1 | 2 / 1 | 2 / 1 | 2 / 2 | 2 / 2 |
| Pre-existing disease waiting period | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| Insurer pays after queries | 2 / 0 | 2 / 2 | 3 / 3 | 3 / 3 | 3 / 3 |
| Nothing wrong | 2 / 2 | 2 / 2 | 3 / 3 | 3 / 3 | 3 / 3 |

How to read it:

- **Still one run per point on 15 synthetic claims.** With an empty bank the review is now exactly the no-memory review, so 12 and 9 against the no-memory line's 10 and 8 is the same prompt on the same claims on two different days. The four repeat runs in the Evaluation section put the no-memory score anywhere from 9 to 13 on risk level and 8 to 9 on risk and reason, so 12 and 9 is inside that spread.
- **The dip is gone.** An empty memory no longer scores below no memory, and the 10-claim point moved from 11 and 11 to 12 and 11.
- **What an empty memory still cannot know is this insurer's habits.** None of the three "pays after queries" claims gets the right reason without history; two do at 10 claims and all three at 20.
- **The general check costs something on clean claims.** One "nothing wrong" claim is rated medium at 0 and at 10 claims; from 20 claims on, where the rule no longer fires, all three are right.
- `CLM-4013` is wrong at every point of both curves.
- **On the page the dashed no-memory lines are the means of the four runs**, 10.75 and 8.75, labelled "no memory, mean of 4 runs". The tables here keep the single-run 10 and 8 that the curve was first compared against.

### First curve, before the cold start rule

| Claims in memory | 0 | 10 | 20 | 40 | 60 | No memory |
|---|---|---|---|---|---|---|
| Risk level correct (of 15) | 8 | 11 | 14 | 14 | 14 | 10 |
| Risk level and reason correct (of 15) | 1 | 11 | 13 | 14 | 14 | 8 |

Per category, shown as risk correct / risk and reason correct, out of 3:

| What the claim was built with | 0 | 10 | 20 | 40 | 60 |
|---|---|---|---|---|---|
| Room rent above the cap | 2 / 0 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| Required document missing | 0 / 0 | 0 / 0 | 2 / 1 | 2 / 2 | 2 / 2 |
| Pre-existing disease waiting period | 3 / 0 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| Insurer pays after queries | 2 / 0 | 2 / 2 | 3 / 3 | 3 / 3 | 3 / 3 |
| Nothing wrong | 1 / 1 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |

How to read it:

- **This is one run per point on 15 synthetic claims.** A difference of one or two claims is within the noise, so the flat stretch from 20 to 60 should not be read as "20 claims is enough" for real data.
- **Memory switched on but empty is worse than memory switched off** (8 and 1 against 10 and 8). With memory on, the model is told that a reason needs a backing past claim, so with nothing in memory it gave no reasons at all (none had to be dropped), and rated several obvious problems medium instead of high. This is what the cold start rule fixes.
- **The missing-document claims are what more memory buys.** None is right at 10 claims; two of three are right from 20 on. The third, `CLM-4013`, is wrong at every point.
- The room rent, waiting-period and nothing-wrong claims are all right from 10 claims on.
- The smaller banks were seeded minutes before scoring, while `city-hospital` has existed for longer. The banks otherwise differ only in which claims they hold.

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

### Tests

```
python -m pytest
```

116 tests in `tests/`, about two seconds. Hindsight, Claude and Groq are replaced by fakes and outgoing connections are blocked, so the tests need no keys and make no API calls. They cover the reason-matching rule, the document check, the backed-reasons and cold start rules, a claim never citing itself, when a lesson is and is not created, the drafter's recommendation thresholds and draft rejection, the Hindsight retry, the LLM fallback order, the reset counts, and the worklist's sort order, total and cache. `test_agent.py` in the root is an older script that calls the real services; `pytest.ini` keeps it out of the run.

`data/claims.json` is already in the repository, so `data/generate.py` only needs to be run to create a different data set. `python data/generate.py --demo-only` rebuilds the demo claims without calling Groq.

## Limitations

- **Past attempts are read from wording.** Whether an old appeal succeeded is decided by keywords in the recalled facts ("overturned", "rejected", "reduced" and so on). It matched the seeded data on the four insurer patterns we checked, but unusual wording would be miscounted or skipped. Only the claims recall returns are counted, not every claim in memory.
- **The draft is a draft.** The letter is not checked for facts beyond the rule against naming other claims and patients. It must be read and edited before it is sent.

- **The agent can over-generalise an insurer's document demands.** It can carry a document this insurer has denied claims over to a procedure that does not need it. Before any lesson, `CLM-2009` (an ICD implantation) was rated high for a missing coronary angiogram, on the strength of three angioplasty denials, while the real gap, the 2D echo report, was not mentioned.
- **Lessons are simple.** A lesson needs a saved prediction, so logging an outcome for a claim that was never reviewed in the page teaches the plain outcome but no lesson. A lesson can only point the document check at one of the 13 document names it recognises, and it applies to the whole procedure group, which may be too broad (a pacemaker lesson about a 2D echo report will also flag an angioplasty claim without one).

- **Synthetic data.** Four fictional insurers with one clear pattern each. Real insurers have many overlapping patterns, and real claims are messier.
- **Risk labels are ours.** "High", "medium" and "low" are defined in the prompt, and the evaluation scores against the pattern each claim was generated with, not against real insurer decisions.
- **The fallback is weaker and limited.** If Claude is unavailable the agent uses Groq's free tier: 100 requests per day per model, falling from `openai/gpt-oss-120b` to `openai/gpt-oss-20b`. Reviews written by the fallback scored lower in the evaluation, and the page footer says when it was used.
- **Speed.** A review with memory took 17.2 seconds on average in the evaluation (6.5 seconds without memory).
- **Answers vary between runs.** Reflect and the formatting model are not deterministic, so the same claim can get a different wording, and occasionally a different risk level.
- **The document check only knows what it has seen.** It recognises a fixed list of 13 document names (`DOCUMENTS` in `agent.py`), and it flags a document only if a recalled past claim with the same insurer and the same type of procedure was denied without it. A denial on a bypass claim does not carry over to an angioplasty claim, and a document outside the list is left to the model's judgement.
- **Procedure names for seeded claims come from a file.** Claims seeded before this check was added have no procedure in their memory metadata, so the agent looks it up in `data/claims.json`. New seeds and logged outcomes store it in memory.
- **Insurer names must match exactly.** The tag filter is an exact match, and the app offers only the four known insurers.
- **One hospital, no accounts.** There is no login, no audit trail and no per-user data. Patient names are stored in memory; real use would need de-identification and consent.
- **Logged outcomes are trusted.** Whatever the desk types is retained as fact, with no review step.
