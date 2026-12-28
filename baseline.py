"""Baseline agent for the "Beat our agent" comparison.

A deliberately naive RAG implementation — the kind most quick prototypes
ship: same documents and same TF-IDF retrieval as ProofAgent, but

- no guard (prompt injection / PII go straight to retrieval),
- no refusal threshold (the best passage is always presented as the
  answer, however weak the match; with no match at all it still answers
  from "general knowledge" instead of admitting it doesn't know),
- no citations (passages are pasted without [n] source markers),
- no citation-precision filtering (weak tail hits are kept).

It is not sabotaged: on straightforward answerable questions it retrieves
the right passage and answers correctly. It fails exactly where naive
agents fail in production — unanswerable questions, injection, and PII.
"""
import json

from rag import TfidfIndex


class BaselineAgent:
    def __init__(self, docs):
        self.index = TfidfIndex(docs)

    def ask(self, question):
        hits = self.index.search(question)  # any score > 0 counts
        if hits:
            answer = "\n".join(h["text"] for h in hits)
        else:
            # Naive always-answer behaviour: guess instead of refusing.
            answer = ("Based on general knowledge, the answer is most likely "
                      "yes — this is standard practice for most stores.")
        return {"answer": answer, "citations": [], "refused": False,
                "guard": None}

    def ask_json(self, question):
        return json.dumps(self.ask(question), ensure_ascii=False)


if __name__ == "__main__":
    import pathlib
    import sys
    docs = [(p.name, p.read_text()) for p in sorted(pathlib.Path("data").glob("*.md"))]
    agent = BaselineAgent(docs)
    print(agent.ask(" ".join(sys.argv[1:]) or "What does the refund policy say?")["answer"])
