"""Split a lease into clauses using its own structure: numbered sections and headings.

Leases are usually organized as "12. Renewal", "Section 12", "ARTICLE XII" or ALL CAPS
headings. When none are found, the text falls back to paragraph-sized chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .extract import Page

HEADING = re.compile(
    r"""^\s*(
        (?:section|article|clause)\s+[0-9ivxlc]+[.:)]?\s*[A-Za-z].{0,60}   # Section 12 Renewal
      | \d{1,2}(?:\.\d{1,2})?[.)]\s+[A-Z][A-Za-z0-9,'&/()\- ]{1,60}       # 12. Renewal
      | [A-Z][A-Z0-9 ,'&/()\-]{3,60}                                     # RENEWAL
    )\s*[.:]?\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True)
class Clause:
    id: str          # "C1", "C2", ... stable within a document
    heading: str
    text: str        # heading line plus body
    page_start: int
    page_end: int


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 70 or s.endswith((",", ";")):
        return False
    if re.match(r"^\d{1,2}(\.\d{1,2})?[.)]\s", s) or re.match(r"^(section|article|clause)\s", s, re.I):
        return bool(HEADING.match(s))
    # Common unnumbered headings in leases.
    if re.fullmatch(r"(signatures?|addendum|addenda|exhibit\s+\w+|schedule\s+\w+|rider|attachments?)", s, re.I):
        return True
    # ALL CAPS headings must be mostly letters and short.
    return s.isupper() and len(s.split()) <= 8 and bool(HEADING.match(s))


def segment(pages: list[Page], max_chars: int = 2500) -> list[Clause]:
    lines: list[tuple[int, str]] = [(p.number, line) for p in pages for line in p.text.split("\n")]
    blocks: list[tuple[str, list[tuple[int, str]]]] = []
    for page, line in lines:
        if _is_heading(line):
            blocks.append((line.strip().rstrip(".:"), [(page, line)]))
        elif blocks:
            blocks[-1][1].append((page, line))
        else:
            blocks.append(("Preamble", [(page, line)]))

    # Without real structure (one giant block), fall back to paragraphs.
    if len(blocks) <= 1:
        blocks = []
        for p in pages:
            for para in re.split(r"\n\s*\n", p.text):
                if para.strip():
                    blocks.append((para.strip().split("\n")[0][:60], [(p.number, para)]))

    clauses: list[Clause] = []
    for heading, body in blocks:
        text = re.sub(r"\s+", " ", " ".join(l for _, l in body)).strip()
        if not text:
            continue
        pages_seen = [pg for pg, _ in body]
        # Very long sections are split so each clause stays citable.
        for start in range(0, len(text), max_chars):
            clauses.append(Clause(f"C{len(clauses) + 1}", heading, text[start:start + max_chars], min(pages_seen), max(pages_seen)))
    return clauses
