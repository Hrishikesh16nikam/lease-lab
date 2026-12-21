"""PDF to text, keeping page numbers so every answer can point back to its page."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str


def normalize(text: str) -> str:
    """Fix the usual PDF artifacts: hyphenated line breaks, curly quotes, odd spaces."""
    text = text.replace("\u00ad", "")                      # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)            # words split across lines
    text = text.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x00A0: " ", 0x2013: "-", 0x2014: "-"})
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def read_pdf(path: str | Path) -> list[Page]:
    reader = PdfReader(str(path))
    pages = [Page(i + 1, normalize(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if not any(p.text for p in pages):
        raise ValueError(f"{path}: no text found. Is it a scanned PDF? Scans need OCR first.")
    return pages
