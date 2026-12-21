"""Find the clauses most relevant to a question with BM25: fast, free, runs locally.

Keyword retrieval is a deliberate baseline. The regression lab compares it with
alternatives (embeddings, different chunking) using the same test set.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .segment import Clause

STOP = set("""a an and are as at be by can do does for from has have how i if in is it its may me my no not of on or
the this to was what when where which who will with would you your shall must any each per""".split())

SYNONYMS = {  # small, lease-specific vocabulary bridges
    "deposit": ["security"], "pets": ["pet", "dog", "cat"], "pet": ["pets", "dog", "cat"], "dog": ["pets"], "cat": ["pets"],
    "sublet": ["subletting", "sublease", "subtenant"], "sublease": ["sublet", "subletting"],
    "break": ["early", "termination", "terminate"], "leave": ["early", "termination"], "move": ["termination"],
    "renew": ["renewal", "renews"], "late": ["late", "unpaid"], "landlord": ["landlord"], "enter": ["entry"],
    "utilities": ["water", "electricity", "heat", "gas", "internet"], "parking": ["parking"], "smoke": ["smoking"],
}


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9$]+", text.lower()):
        if w in STOP:
            continue
        # Light stemming: "dogs" -> "dog", "renewed" -> "renew", "subletting" -> "sublett".
        for suffix in ("ing", "ed", "es"):
            if len(w) > 5 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        else:
            if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                w = w[:-1]
        out.append(w)
    return out


class BM25:
    def __init__(self, clauses: list[Clause], k1: float = 1.4, b: float = 0.75, synonyms: bool = True, heading_boost: int = 0):
        self.clauses, self.use_synonyms = clauses, synonyms
        # heading_boost repeats a clause's heading words, so "16. Notices" ranks first for "notice".
        self.docs = [Counter(tokens(c.text) + tokens(c.heading) * heading_boost) for c in clauses]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = 4) -> list[tuple[Clause, float]]:
        q = tokens(query)
        expanded = q + ([s for t in q for s in tokens(" ".join(SYNONYMS.get(t, [])))] if self.use_synonyms else [])
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in expanded:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg))
            scores.append((self.clauses[i], s))
        scores.sort(key=lambda x: -x[1])
        return [x for x in scores[:k] if x[1] > 0]
