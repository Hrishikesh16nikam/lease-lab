"""Answer a question from a lease, and refuse to show anything we can't verify.

The model may only answer from the clauses it is given, must quote the exact
words it relies on, and must say "not stated" when the lease doesn't cover the
question. Code then checks every quote against the cited clause. A reply with a
quote that isn't in the lease gets one retry; if it still fails, the user sees
"couldn't verify" instead of a confident wrong answer.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm import Model
from .redact import redact
from .retrieve import BM25
from .segment import Clause

SYSTEM = """You answer questions about one residential lease, using ONLY the clauses provided.
Reply with JSON only, in this exact shape:
{"status": "answered" | "not_stated", "answer": "<one or two plain-English sentences>",
 "citations": [{"clause": "<clause id like C4>", "quote": "<exact words copied from that clause>"}]}
Rules:
- Every fact in the answer must be supported by a citation. Quotes must be copied word for word, 5 to 40 words long.
- If the clauses do not answer the question, reply {"status": "not_stated", "answer": "The lease doesn't say.", "citations": []}.
- Never use outside knowledge about laws or typical leases. Never guess."""


@dataclass
class Citation:
    clause: str
    quote: str
    page: int | None = None


@dataclass
class Result:
    status: str  # answered | not_stated | unverified
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    attempts: int = 1
    problems: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # summed tokens and time across attempts


def _norm(s: str) -> str:
    s = s.lower().translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'})
    return re.sub(r"\s+", " ", re.sub(r"[^\w$%.,'\" ]", " ", s)).strip()


def parse(reply: str) -> dict:
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        raise ValueError("reply contained no JSON object")
    data = json.loads(m.group(0))
    if data.get("status") not in ("answered", "not_stated") or not isinstance(data.get("citations", []), list):
        raise ValueError("reply did not follow the required shape")
    return data


def check(data: dict, shown: dict[str, Clause], redacted: dict[str, str]) -> list[str]:
    """Problems with a parsed reply; an empty list means every citation is verified."""
    problems = []
    if data["status"] == "answered" and not data.get("citations"):
        problems.append("answered without any citation")
    for c in data.get("citations", []):
        cid, quote = str(c.get("clause", "")), str(c.get("quote", ""))
        if cid not in shown:
            problems.append(f"cited {cid}, which was not provided")
        elif len(quote.split()) < 3:
            problems.append(f"quote from {cid} is too short to verify")
        elif _norm(quote) not in _norm(redacted[cid]):
            problems.append(f"quote not found in {cid}: \"{quote[:60]}\"")
    return problems


def ask(question: str, clauses: list[Clause], model: Model, k: int = 4, names: list[str] = (), index: BM25 | None = None,
        system: str = SYSTEM) -> Result:
    hits = (index or BM25(clauses)).search(question, k=k)
    shown = {c.id: c for c, _ in hits}
    if not shown:
        return Result("not_stated", "The lease doesn't say.", retrieved=[])
    redacted = {cid: redact(c.text, list(names)) for cid, c in shown.items()}
    context = "\n\n".join(f"[{cid}] (page {shown[cid].page_start}) {txt}" for cid, txt in redacted.items())
    user = f"Lease clauses:\n{context}\n\nQuestion: {redact(question, list(names))}"

    problems: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "ms": 0}
    for attempt in (1, 2):
        prompt = user if attempt == 1 else f"{user}\n\nYour previous reply was rejected: {'; '.join(problems)}. Copy quotes exactly, or reply not_stated."
        try:
            text = model.complete(system, prompt)
            for k in usage:
                usage[k] += int(getattr(model, "last_usage", {}).get(k, 0) or 0)
            data = parse(text)
            problems = check(data, shown, redacted)
        except (ValueError, json.JSONDecodeError) as e:
            data, problems = None, [str(e)]
        if not problems and data is not None:
            cites = [Citation(c["clause"], c["quote"], shown[c["clause"]].page_start) for c in data.get("citations", [])]
            return Result(data["status"], data.get("answer", "").strip(), cites, list(shown), attempt, usage=usage)
    return Result("unverified", "I couldn't verify an answer from this lease. Check the cited sections yourself.", [], list(shown), 2, problems, usage)
