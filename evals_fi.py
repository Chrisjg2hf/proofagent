"""Future AGI evaluation harness.

Uses Future AGI's agent-learning-kit local metrics
(`from fi.alk.evals import evaluate`, no API key needed) when installed:
  pip install agent-learning-kit==0.3.8
If the SDK is not installed, falls back to equivalent local checks and marks
every result future_agi=False — fallback results are never presented as
Future AGI scores. Hosted Turing templates (groundedness/toxicity) need
FI_API_KEY + FI_SECRET_KEY and AI credits; not used by default.
"""
import json

try:
    from fi.alk.evals import evaluate as _fi_evaluate
    HAS_FI = True
except ImportError:
    HAS_FI = False


def _check(metric, output, **kw):
    if HAS_FI:
        r = _fi_evaluate(metric, output=output, **kw)
        return {"metric": metric, "score": r.score, "passed": bool(r.passed),
                "reason": r.reason, "future_agi": True}
    if metric == "contains":
        ok = kw.get("keyword", "") in output
        return {"metric": metric, "score": 1.0 if ok else 0.0, "passed": ok,
                "reason": "local fallback (SDK not installed)", "future_agi": False}
    if metric == "is_json":
        try:
            json.loads(output)
            ok = True
        except (ValueError, TypeError):
            ok = False
        return {"metric": metric, "score": 1.0 if ok else 0.0, "passed": ok,
                "reason": "local fallback (SDK not installed)", "future_agi": False}
    raise ValueError(metric)


def evaluate_answer(result, answer_json):
    """Score one agent result: citations present (or a clean refusal) + valid JSON."""
    checks = [_check("is_json", answer_json)]
    if result["refused"]:
        checks.append(_check("contains", result["answer"],
                             keyword="won't guess") if not result["guard"]
                      else _check("contains", result["answer"], keyword="Blocked by guard"))
    else:
        checks.append(_check("contains", result["answer"], keyword="[1]"))
    return checks
