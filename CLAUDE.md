# Claim Denial Agent (HackwithHyderabad 4.0)

Deadline: tonight 11:59 pm. Feature freeze at 8 pm. Keep everything simple.

## Product
A hospital billing desk tool. Before a claim is submitted, the agent checks it
against past denials stored in Hindsight memory and returns: risk level, likely
denial reasons, fixes that worked before, and the past claims it is citing.
When an outcome comes back, the user logs it and the agent learns from it.

## Stack
- Python, Streamlit (single page)
- Hindsight Cloud for memory (retain, recall, reflect). One bank per hospital.
- Groq for the LLM. Keys are in .env (HINDSIGHT_API_KEY, GROQ_API_KEY).

## Rules
- Read the Hindsight docs (https://hindsight.vectorize.io/) before writing any
  Hindsight code. Do not guess package or method names.
- Synthetic data only. Fictional insurers and patients.
- No auth, no database, no file upload, no OCR.
- Never print or commit .env. Add it to .gitignore.
- Handle LLM function-calling errors with one retry, then a plain-text fallback.
