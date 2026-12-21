"""The regression lab: run a question set, score every answer, compare runs.

Scores are deterministic wherever possible. An answer is correct when it
contains every required fact, and its citations count as accurate when they
point to the sections the answer key names. Each miss gets a single label, so a
report says not just how many failed but why.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .answer import SYSTEM, ask
from .extract import read_pdf
from .llm import Model
from .redact import load_names
from .retrieve import BM25
from .segment import Clause, segment
from .stats import percentile, wilson

PROMPTS = {
    "default": SYSTEM,
    # The default rules plus one: a conditional rule answers the question. Targets the
    # over-refusal on "Can I have a dog?" ("No dogs ... without Landlord's prior written consent").
    "conditional": SYSTEM + "\n- A rule with a condition still answers the question. For example, if pets are not permitted "
                            "without the landlord's written consent, answer that they need written consent, and cite that rule.",
    # A shorter prompt, kept so the lab can measure whether the detailed rules matter.
    "minimal": 'Answer the question from the lease clauses. Reply with JSON: {"status": "answered" or "not_stated", '
               '"answer": "...", "citations": [{"clause": "C1", "quote": "exact words"}]}.',
}

# US dollars per million tokens, for the cost column. Update to current prices for your model.
PRICES = {"claude-haiku-5-5": (1.0, 5.0)}


@dataclass
class Config:
    name: str = "baseline"
    k: int = 4                 # clauses retrieved per question
    max_chars: int = 2500      # longest clause before it is split
    synonyms: bool = True      # lease-specific word bridges in retrieval
    heading_boost: int = 0     # extra weight for section headings in retrieval
    prompt: str = "default"
    model: str = "claude-haiku-5-5"

    @staticmethod
    def load(path: str | Path) -> "Config":
        return Config(**json.loads(Path(path).read_text(encoding="utf-8")))


def load_set(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def section_matches(heading: str, wanted: str) -> bool:
    h = heading.strip().lower()
    w = wanted.strip().lower()
    return h.startswith(f"{w}.") or h.startswith(f"{w} ") or h == w or h.startswith(f"section {w}") or h.startswith(f"article {w}")


def has_fact(answer: str, fact: str) -> bool:
    a = answer.lower().replace(",", "")
    return any(alt.strip().lower().replace(",", "") in a for alt in fact.split("|"))


def label(q: dict, retrieved: list[Clause], result) -> str:
    """One label per question: 'pass' or the first thing that went wrong."""
    hit = any(section_matches(c.heading, s) for c in retrieved for s in q["expected_sections"])
    if result is None:  # retrieval-only run
        return "pass" if (hit or not q["answerable"]) else "retrieval_miss"
    if not q["answerable"]:
        return {"not_stated": "pass", "unverified": "unverified"}.get(result.status, "hallucination")
    if not hit:
        return "retrieval_miss"
    if result.status == "not_stated":
        return "over_refusal"
    if result.status == "unverified":
        return "unverified"
    if not all(has_fact(result.answer, f) for f in q["facts"]):
        return "missing_fact"
    by_id = {c.id: c for c in retrieved}
    cited_ok = result.citations and all(
        ci.clause in by_id and any(section_matches(by_id[ci.clause].heading, s) for s in q["expected_sections"]) for ci in result.citations)
    return "pass" if cited_ok else "wrong_citation"


def run(set_path: str | Path, docs_dir: str | Path, cfg: Config, model: Model | None = None, names_file: str | None = None) -> dict:
    """Run every question. With model=None, only retrieval is scored (free and deterministic)."""
    questions = load_set(set_path)
    names = load_names(names_file)
    docs: dict[str, tuple[list[Clause], BM25]] = {}
    rows = []
    started = time.time()
    for q in questions:
        if q["doc"] not in docs:
            clauses = segment(read_pdf(Path(docs_dir) / q["doc"]), max_chars=cfg.max_chars)
            docs[q["doc"]] = (clauses, BM25(clauses, synonyms=cfg.synonyms, heading_boost=cfg.heading_boost))
        clauses, index = docs[q["doc"]]
        retrieved = [c for c, _ in index.search(q["question"], k=cfg.k)]
        result = ask(q["question"], clauses, model, k=cfg.k, names=names, index=index, system=PROMPTS[cfg.prompt]) if model else None
        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"], "answerable": q["answerable"],
            "retrieved": [c.heading for c in retrieved],
            "status": result.status if result else None,
            "answer": result.answer if result else None,
            "citations": [asdict(c) for c in result.citations] if result else [],
            "attempts": result.attempts if result else 0,
            "usage": result.usage if result else {},
            "label": label(q, retrieved, result),
        })
    return {"config": asdict(cfg), "set": str(set_path), "retrieval_only": model is None,
            "created": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - started, 1),
            "rows": rows, "summary": summarize(rows, cfg, retrieval_only=model is None)}


def _rate(rows: list[dict], ok) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if ok(r))
    lo, hi = wilson(k, n)
    return {"value": round(k / n, 4) if n else None, "n": n, "ci": [round(lo, 4), round(hi, 4)]}


def summarize(rows: list[dict], cfg: Config, retrieval_only: bool) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    s = {"retrieval_recall": _rate(ans, lambda r: r["label"] != "retrieval_miss")}
    if retrieval_only:
        return s
    answered = [r for r in ans if r["status"] == "answered"]
    s["answer_accuracy"] = _rate(ans, lambda r: r["label"] == "pass")
    s["citation_accuracy"] = _rate(answered, lambda r: r["label"] not in ("wrong_citation",))
    s["refusal_accuracy"] = _rate(una, lambda r: r["label"] == "pass")
    s["hallucination_rate"] = _rate(una, lambda r: r["label"] == "hallucination")
    s["unverified_rate"] = _rate(rows, lambda r: r["status"] == "unverified")
    s["overall_pass"] = _rate(rows, lambda r: r["label"] == "pass")
    tin = sum(r["usage"].get("input_tokens", 0) for r in rows)
    tout = sum(r["usage"].get("output_tokens", 0) for r in rows)
    pin, pout = PRICES.get(cfg.model, (0.0, 0.0))
    ms = [r["usage"].get("ms", 0) for r in rows if r["usage"].get("ms")]
    s["cost"] = {"input_tokens": tin, "output_tokens": tout, "usd": round((tin * pin + tout * pout) / 1e6, 4),
                 "p50_ms": percentile(ms, 0.5), "p95_ms": percentile(ms, 0.95)}
    s["failures"] = dict(Counter(r["label"] for r in rows if r["label"] != "pass"))
    return s


# ---- comparing runs ----------------------------------------------------------------

GATED = ["overall_pass", "answer_accuracy", "refusal_accuracy", "retrieval_recall"]


def compare(base: dict, new: dict, tolerance: float = 0.05, max_new_failures: int = 1) -> dict:
    """A run regresses if a gated score drops by more than `tolerance`, or if more
    questions newly fail than newly pass (beyond `max_new_failures`). Question-level
    flips make the result explainable: you see exactly which questions changed."""
    b = {r["id"]: r for r in base["rows"]}
    flips = {"newly_failing": [], "newly_passing": []}
    for r in new["rows"]:
        old = b.get(r["id"])
        if not old:
            continue
        if old["label"] == "pass" and r["label"] != "pass":
            flips["newly_failing"].append({"id": r["id"], "question": r["question"], "label": r["label"]})
        elif old["label"] != "pass" and r["label"] == "pass":
            flips["newly_passing"].append({"id": r["id"], "question": r["question"]})
    deltas, reasons = {}, []
    for m in GATED:
        if m in base["summary"] and m in new["summary"]:
            d = new["summary"][m]["value"] - base["summary"][m]["value"]
            deltas[m] = round(d, 4)
            if d < -tolerance:
                reasons.append(f"{m} dropped {abs(d):.0%} (more than the {tolerance:.0%} tolerance)")
    net = len(flips["newly_failing"]) - len(flips["newly_passing"])
    if net > max_new_failures:
        reasons.append(f"{net} more questions fail than before")
    return {"regressed": bool(reasons), "reasons": reasons, "deltas": deltas, "flips": flips}


# ---- reports -------------------------------------------------------------------------

LABELS = {"value": "Score", "retrieval_recall": "Retrieval recall", "answer_accuracy": "Answer accuracy",
          "citation_accuracy": "Citation accuracy", "refusal_accuracy": "Correct refusals",
          "hallucination_rate": "Hallucinations", "unverified_rate": "Unverified", "overall_pass": "Overall"}


def fmt(m: dict) -> str:
    if m["value"] is None:
        return "n/a"
    return f"{m['value']:.0%} ({m['ci'][0]:.0%}–{m['ci'][1]:.0%}, n={m['n']})"


def report(run_: dict) -> str:
    s = run_["summary"]
    c = run_["config"]
    lines = [f"## Run: {c['name']}", "",
             f"Set `{Path(run_['set']).name}` · k={c['k']} · chunk {c['max_chars']} chars · synonyms {'on' if c['synonyms'] else 'off'} · heading boost {c.get('heading_boost', 0)}"
             + ("" if run_["retrieval_only"] else f" · prompt `{c['prompt']}` · model `{c['model']}`"), "",
             "| Metric | Score (95% interval) |", "| --- | --- |"]
    for k in ["retrieval_recall", "answer_accuracy", "citation_accuracy", "refusal_accuracy", "hallucination_rate", "unverified_rate", "overall_pass"]:
        if k in s:
            lines.append(f"| {LABELS[k]} | {fmt(s[k])} |")
    if "cost" in s:
        co = s["cost"]
        lines += ["", f"Cost: ${co['usd']} for {co['input_tokens'] + co['output_tokens']:,} tokens · latency p50 {co['p50_ms']} ms, p95 {co['p95_ms']} ms"]
    by_cat: dict[str, list] = defaultdict(list)
    for r in run_["rows"]:
        by_cat[r["category"]].append(r["label"] == "pass")
    lines += ["", "| Category | Passed |", "| --- | --- |"]
    for cat, ok in sorted(by_cat.items()):
        lines.append(f"| {cat} | {sum(ok)}/{len(ok)} |")
    fails = [r for r in run_["rows"] if r["label"] != "pass"]
    if fails:
        lines += ["", "### Failures", ""]
        groups: dict[str, list] = defaultdict(list)
        for r in fails:
            groups[r["label"]].append(r)
        for lab, rs in sorted(groups.items()):
            lines.append(f"**{lab.replace('_', ' ')}** ({len(rs)})")
            for r in rs:
                lines.append(f"- `{r['id']}` {r['question']} — retrieved: {', '.join(r['retrieved'][:3]) or 'nothing'}")
            lines.append("")
    return "\n".join(lines)


def compare_report(cmp: dict, base_name: str, new_name: str) -> str:
    lines = [f"## {new_name} vs {base_name}: {'REGRESSION' if cmp['regressed'] else 'no regression'}", ""]
    lines += [f"- {r}" for r in cmp["reasons"]] + ([""] if cmp["reasons"] else [])
    lines += ["| Metric | Change |", "| --- | --- |"] + [f"| {LABELS.get(m, m)} | {d:+.0%} |" for m, d in cmp["deltas"].items()]
    for kind, title in [("newly_failing", "Newly failing"), ("newly_passing", "Newly passing")]:
        if cmp["flips"][kind]:
            lines += ["", f"**{title}**"] + [f"- `{f['id']}` {f['question']}" + (f" ({f['label'].replace('_', ' ')})" if "label" in f else "") for f in cmp["flips"][kind]]
    return "\n".join(lines)
