# Claim Denial Agent (HackwithHyderabad 4.0)

Deadline: tonight 11:59 pm. Feature freeze at 8 pm. Keep everything simple.

## Product
A hospital billing desk tool. Before a claim is submitted, the agent checks it
against past denials stored in Hindsight memory and returns: risk level, likely
denial reasons, fixes that worked before, and the past claims it is citing.
When an outcome comes back, the user logs it and the agent learns from it.

## Stack
- Python. `agent.py` holds all the logic; `server.py` (FastAPI) serves the API and the
  single static page `static/index.html` (Tailwind CDN, plain JS). Run: `python server.py`.
  `app.py` is the older Streamlit page, kept as a fallback.
- Hindsight Cloud for memory (retain, recall, reflect). One bank per hospital:
  `city-hospital` holds the 60 seeded claims. Lessons (`LESSON-...`) and appeal results
  (`APPEAL-...`) are extra documents in the same bank. `curve-00/10/20/40` are
  evaluation-only banks made by `curve.py`.
- Claude API for the LLM (official `anthropic` SDK): `CLAUDE_MODEL` (Claude Haiku 5.5)
  writes reviews, `CLAUDE_WRITER_MODEL` (Claude Sonnet 5.5) writes appeal and query-reply
  drafts. Groq is the fallback for both.
- Keys are in .env (HINDSIGHT_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY).
- Decisions that must be dependable are made in code, not by the model: the document
  check, lessons, attempt counts and the appeal recommendation.
- Cold start: with fewer than 3 past claims recalled for an insurer, a review adds a general
  check (the no-memory prompt) and marks those reasons `general`.
- Tests: `python -m pytest` (the `tests/` folder; Hindsight and the LLMs are mocked, no network).
  Never run the root `test_agent.py`, it calls the real services.
- Evaluations: `eval_v2.py` (15 held-out claims, memory on and off) and `curve.py`
  (the same claims against smaller memories). Do not tune prompts on them.

## Rules
- Read the Hindsight docs (https://hindsight.vectorize.io/) before writing any
  Hindsight code. Do not guess package or method names.
- Synthetic data only. Fictional insurers and patients.
- No auth, no database, no file upload, no OCR.
- Never print or commit .env. Add it to .gitignore.
- Handle LLM function-calling errors with one retry, then a plain-text fallback.
