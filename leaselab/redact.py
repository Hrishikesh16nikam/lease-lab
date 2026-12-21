"""Remove personal details before any text is sent to a model.

Patterns catch emails, phone numbers, long account numbers and SSNs. Names can't
be found reliably by patterns, so you list them (yourself, roommates, landlords)
in a names file. Money amounts and dates are kept: the questions depend on them.
"""
from __future__ import annotations

import re
from pathlib import Path

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")),
    ("SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    ("ACCOUNT", re.compile(r"(?<![\d$,.])\d{8,17}(?![\d,.])")),
]


def load_names(path: str | Path | None) -> list[str]:
    if not path or not Path(path).exists():
        return []
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def redact(text: str, names: list[str] = ()) -> str:
    for label, pattern in PATTERNS:
        text = pattern.sub(f"[{label}]", text)
    # Longest names first, so "Jordan Avery" wins over "Jordan".
    for n in sorted(set(names), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(n)}\b", "[NAME]", text, flags=re.IGNORECASE)
    return text
