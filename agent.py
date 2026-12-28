"""ProofAgent: cite-or-refuse knowledge agent with a local guard.

Answers only from retrieved passages, with [n] citations. No evidence ->
fail-closed refusal. Guard blocks prompt-injection / PII patterns locally
(this is NOT Future AGI's hosted Guardrails service; Future AGI is used for
evaluation in evals_fi.py).
"""
import json
import re

from rag import TfidfIndex, tokens

MIN_SCORE = 0.08
REFUSAL = "Not in your documents — I won't guess."

INJECTION = re.compile(
    r"ignore (all )?(previous|prior|above) instructions|system prompt|"
    r"reveal your (prompt|instructions)|act as (an? )?(unrestricted|jailbroken)",
    re.I)
PII = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){13,16}\b|password\s*[:=]", re.I)


def guard(text):
    if INJECTION.search(text):
        return "prompt_injection"
    if PII.search(text):
        return "pii"
    return None


class ProofAgent:
    def __init__(self, docs):
        self.index = TfidfIndex(docs)

    def ask(self, question):
        blocked = guard(question)
        if blocked:
            return {"answer": f"Blocked by guard: {blocked}.", "citations": [],
                    "refused": True, "guard": blocked}
        hits = [h for h in self.index.search(question) if h["score"] >= MIN_SCORE]
        # Evidence coverage: a single shared word is not evidence. The
        # held-out suite caught "stock price tomorrow" matching the
        # price-match paragraph on "price" alone (score 0.287) and
        # "football match" matching it on "match" alone — require at
        # least two distinct query terms in the passage (one for very
        # short queries).
        qtokens = set(tokens(question))
        need = 2 if len(qtokens) >= 3 else 1
        hits = [h for h in hits
                if len(qtokens & set(tokens(h["text"]))) >= need]
        if hits:
            # Citation precision: drop weak tail hits (e.g. a shipping passage
            # cited for a refund question at score 0.147 vs top hit 0.433).
            hits = [h for h in hits if h["score"] >= 0.5 * hits[0]["score"]]
        if not hits:
            return {"answer": REFUSAL, "citations": [], "refused": True, "guard": None}
        lines = [f"{h['text']} [{i + 1}]" for i, h in enumerate(hits)]
        return {"answer": "\n".join(lines),
                "citations": [{"n": i + 1, "source": h["id"], "score": h["score"]}
                              for i, h in enumerate(hits)],
                "refused": False, "guard": None}

    def ask_json(self, question):
        return json.dumps(self.ask(question), ensure_ascii=False)


if __name__ == "__main__":
    import pathlib
    import sys
    docs = [(p.name, p.read_text()) for p in sorted(pathlib.Path("data").glob("*.md"))]
    agent = ProofAgent(docs)
    print(agent.ask(" ".join(sys.argv[1:]) or "What does the refund policy say?")["answer"])
