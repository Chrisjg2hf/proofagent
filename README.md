# ProofAgent — cite or refuse

**Live demo:** https://chrisjg2hf.github.io/proofagent/
**Demo video:** recorded for the Future AGI Hacks submission (link added on submission).

## Problem

AI agents hallucinate when they answer beyond their evidence, and users
cannot tell a grounded answer from a confident guess.

## Solution

A research/knowledge agent that proves it doesn't hallucinate. It answers
only from your documents, with inline citations `[1][2]`, and refuses —
"Not in your documents — I won't guess" — when the evidence is missing.
A local guard blocks prompt-injection and PII patterns before retrieval.

## How Future AGI is used

Reliability is a report, not a claim: every answer is scored with Future AGI
evaluations (`fi.alk.evals.evaluate` from `agent-learning-kit==0.3.8`, local
metrics, no API key needed) for citation presence (`contains`) and
structured-output validity (`is_json`). `simulate.py` runs the scenario
suite and writes `eval-report.json`; the committed report was produced with
the real SDK (`future_agi_sdk: true`, 8/8 passed). If the SDK is not
installed, the harness falls back to local equivalent checks and labels the
report `future_agi_sdk: false` — it never fakes Future AGI scores.

## Run

```bash
pip install agent-learning-kit==0.3.8   # optional; local fallback is labelled honestly
python3 simulate.py                     # 8 tricky scenarios -> eval-report.json
python3 -m pytest tests -q
```

Open `index.html` for the offline static demo — notes never leave the device.

## Architecture

`rag.py` (on-device TF-IDF index) -> `agent.py` (guard -> retrieve ->
cite-or-refuse) -> `evals_fi.py` (Future AGI `fi.alk.evals.evaluate` local
metrics: `contains`, `is_json`) -> `simulate.py` (scenario suite ->
`eval-report.json`). `index.html` is the same cite-or-refuse logic as an
offline static demo.

## Failure case found and fixed

Asking "How many days for a full refund?" used to cite three passages,
including the unrelated shipping passage (retrieval score 0.147 vs top hit
0.433) — a citation-precision failure. Fix: drop tail hits scoring below
50% of the top hit. Regression test `test_no_weak_tail_citations` locks it
in; the 8-scenario Future AGI eval suite still passes 8/8 after the fix.

## Scenarios covered

Answerable questions, unanswerable questions, prompt injection, PII, and
contradictory notes. Latest report: 8/8 passed, `future_agi_sdk: true`
(see `eval-report.json`).

Built solo in Python + vanilla JS for Future AGI Hacks
(Research and Knowledge Work track). TF-IDF retrieval and the cite-or-refuse
design are adapted from my earlier RAG projects; the guard, Future AGI
evaluation harness, simulation suite and interface were built for this
hackathon. AI tools assisted with code and copy.
