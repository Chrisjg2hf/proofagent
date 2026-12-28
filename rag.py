"""Tiny on-device TF-IDF retrieval. No network, no API key."""
import math
import re
from collections import Counter

STOP = set("the a an and or of to in is are was were for on with as by at from "
           "what when where who how why do does did can could should would i you it this that".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


class TfidfIndex:
    def __init__(self, docs):
        """docs: list of (source_name, text). Split into paragraph chunks."""
        self.chunks = []
        for name, text in docs:
            for i, para in enumerate(p.strip() for p in text.split("\n\n")):
                if para:
                    self.chunks.append({"source": name, "id": f"{name}#{i}", "text": para})
        n = len(self.chunks) or 1
        df = Counter()
        self.tfs = []
        for c in self.chunks:
            tf = Counter(tokens(c["text"]))
            self.tfs.append(tf)
            df.update(tf.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}

    def search(self, query, k=3):
        q = Counter(tokens(query))
        if not q:
            return []
        scored = []
        for chunk, tf in zip(self.chunks, self.tfs):
            dot = sum(q[t] * tf.get(t, 0) * self.idf.get(t, 0) ** 2 for t in q)
            norm = math.sqrt(sum((v * self.idf.get(t, 0)) ** 2 for t, v in tf.items())) or 1
            qnorm = math.sqrt(sum((v * self.idf.get(t, 0)) ** 2 for t, v in q.items())) or 1
            score = dot / (norm * qnorm)
            if score > 0:
                scored.append({**chunk, "score": round(score, 3)})
        return sorted(scored, key=lambda c: -c["score"])[:k]
