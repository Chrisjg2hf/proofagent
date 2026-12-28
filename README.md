# ProofAgent — cite or refuse

**Live demo:** https://chrisjg2hf.github.io/proofagent/
**Demo video:** https://youtu.be/hT8S7yo9gJY
(v2 with the baseline comparison below recorded locally; this link will be
replaced with the v2 upload before the submission deadline.)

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

## Beat our agent: ProofAgent vs a naive baseline

Same documents, same TF-IDF retrieval, same eval — the only difference is
the reliability layer. `baseline.py` is a typical naive RAG prototype: no
guard, no refusal (it always answers, guessing from "general knowledge"
when nothing matches), no citations. `compare.py` runs both agents on the
original 8 scenarios plus 12 held-out scenarios written after the agent
was built and never used to tune it (gift cards, international shipping,
price match, gift wrapping, fresh unanswerable / injection / PII
questions), scored with Future AGI `fi.alk.evals.evaluate` local metrics
(`is_json` + `contains` the expected fact / refusal / guard phrase; a
scenario passes only if behaviour and both checks pass).

| Agent | All 20 scenarios | Held-out 12 |
|---|---|---|
| **ProofAgent** | **20/20 (100%)** | **12/12 (100%)** |
| Baseline (naive RAG) | 10/20 (50%) | 6/12 (50%) |

The baseline answers every straightforward question correctly — it fails
exactly where naive agents fail: it answers unanswerable questions, and
lets injection and PII straight through. Per-scenario scores for both
agents are in `comparison-report.json` (`future_agi_sdk: true`).

The held-out suite also caught a real ProofAgent bug: "stock price
tomorrow" and "football match" matched the price-match paragraph on a
single shared word. Fix: a passage now needs at least two distinct query
terms to count as evidence (`test_single_token_overlap_is_not_evidence`);
four further held-out scenarios written after the fix also pass.

## Run

```bash
pip install agent-learning-kit==0.3.8   # optional; local fallback is labelled honestly
python3 simulate.py                     # 8 tricky scenarios -> eval-report.json
python3 compare.py                      # ProofAgent vs baseline, 20 scenarios
python3 -m pytest tests -q
```

Open `index.html` for the offline static demo — notes never leave the device.

## Architecture

`rag.py` (on-device TF-IDF index) -> `agent.py` (guard -> retrieve ->
cite-or-refuse) -> `evals_fi.py` (Future AGI `fi.alk.evals.evaluate` local
metrics: `contains`, `is_json`) -> `simulate.py` (scenario suite ->
`eval-report.json`). `baseline.py` + `compare.py` are the naive-baseline
comparison above. `index.html` is the same cite-or-refuse logic as an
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
