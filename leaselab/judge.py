"""An AI judge for answers fact-matching can't score, checked against human labels first.

A judge is only useful if it agrees with people. `calibrate` compares its
verdicts with your own labels and reports agreement and Cohen's kappa. Trust the
judge only if kappa is high (roughly 0.8 or more).
"""
from __future__ import annotations

import json
from pathlib import Path

from .llm import Model
from .stats import cohen_kappa

JUDGE = """You grade an answer about a lease against a reference.
Reply with JSON only: {"correct": true or false, "reason": "<short>"}.
An answer is correct if it states the same facts as the reference, with nothing contradicting it. Wording may differ."""


def judge(model: Model, question: str, reference: str, answer: str) -> bool:
    reply = model.complete(JUDGE, f"Question: {question}\nReference: {reference}\nAnswer: {answer}")
    start, end = reply.find("{"), reply.rfind("}")
    return bool(json.loads(reply[start:end + 1]).get("correct"))


def calibrate(model: Model, run_: dict, labels_path: str | Path, references: dict[str, str]) -> dict:
    """labels file: one {"id": "s01", "correct": true} per line, written by you after reading the answers."""
    human = {d["id"]: bool(d["correct"]) for d in map(json.loads, Path(labels_path).read_text(encoding="utf-8").splitlines()) if d}
    rows = [r for r in run_["rows"] if r["id"] in human and r.get("answer")]
    machine = [judge(model, r["question"], references.get(r["id"], ""), r["answer"]) for r in rows]
    people = [human[r["id"]] for r in rows]
    agree = sum(a == b for a, b in zip(machine, people))
    return {"n": len(rows), "agreement": round(agree / len(rows), 3) if rows else None, "kappa": round(cohen_kappa(machine, people), 3),
            "disagreements": [r["id"] for r, a, b in zip(rows, machine, people) if a != b]}
