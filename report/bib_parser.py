"""BibTeX parser and IEEE/NeurIPS citation formatter for SL5-Verify paper generation.

Reads `report/references.bib` directly so every citation in `report/build_paper.py`
is guaranteed to exist in the live-verified bibliography (zero undefined `[?]` keys).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ENTRY_HEADER_RE = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,")
FIELD_RE = re.compile(r"([a-zA-Z0-9_\-]+)\s*=\s*")


@dataclass(frozen=True)
class BibEntry:
    entry_type: str
    key: str
    fields: dict[str, str]


def _clean_latex(text: str) -> str:
    """Convert light BibTeX/LaTeX markup into clean Unicode text for ReportLab."""
    s = text.strip()
    # Handle common LaTeX accents
    replacements = {
        r"{\o}": "ø",
        r"\o": "ø",
        r"{\'e}": "é",
        r"\'e": "é",
        r"{\'a}": "á",
        r"{\"o}": "ö",
        r"{\"u}": "ü",
        r"{\~n}": "ñ",
        r"\_": "_",
        r"\&": "&",
        "--": "–",
        "~": " ",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Strip protective braces
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_fields(body: str) -> dict[str, str]:
    """Parse key = {value} or key = "value" or bare month/year fields from BibTeX body."""
    # Remove outer @type{key, ... }
    first_comma = body.find(",")
    if first_comma == -1:
        return {}
    inner = body[first_comma + 1 : body.rfind("}")].strip()

    fields: dict[str, str] = {}
    idx = 0
    n = len(inner)
    while idx < n:
        # Skip whitespace and commas
        while idx < n and inner[idx] in " \t\r\n,":
            idx += 1
        if idx >= n:
            break
        m = FIELD_RE.match(inner, idx)
        if not m:
            # Skip unexpected line/comment
            nl = inner.find("\n", idx)
            if nl == -1:
                break
            idx = nl + 1
            continue
        fname = m.group(1).lower()
        idx = m.end()
        while idx < n and inner[idx] in " \t\r\n":
            idx += 1
        if idx >= n:
            break
        ch = inner[idx]
        if ch == "{":
            depth = 0
            start = idx + 1
            while idx < n:
                if inner[idx] == "{":
                    depth += 1
                elif inner[idx] == "}":
                    depth -= 1
                    if depth == 0:
                        val = inner[start:idx]
                        idx += 1
                        break
                idx += 1
            else:
                val = inner[start:]
        elif ch == '"':
            start = idx + 1
            idx += 1
            while idx < n and inner[idx] != '"':
                idx += 1
            val = inner[start:idx]
            idx += 1
        else:
            start = idx
            while idx < n and inner[idx] not in ",\r\n}":
                idx += 1
            val = inner[start:idx].strip()
        fields[fname] = _clean_latex(val)
    return fields


def load_bibtex(bib_path: Path) -> dict[str, BibEntry]:
    """Load and parse all entries from `report/references.bib`."""
    text = bib_path.read_text(encoding="utf-8")
    entries: dict[str, BibEntry] = {}
    for match in ENTRY_HEADER_RE.finditer(text):
        etype = match.group(1).lower()
        key = match.group(2).strip()
        if etype in {"comment", "preamble", "string"}:
            continue
        start = match.start()
        brace_start = text.find("{", start)
        depth = 0
        end = brace_start
        for i in range(brace_start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        body = text[start:end]
        entries[key] = BibEntry(entry_type=etype, key=key, fields=_parse_fields(body))
    return entries


def _format_authors(raw_author: str) -> str:
    """Format BibTeX author list concisely (up to 3 authors + et al. for long lists)."""
    parts = [p.strip() for p in re.split(r"\s+and\s+", raw_author) if p.strip()]
    formatted: list[str] = []
    for p in parts:
        if "," in p:
            last, first = [x.strip() for x in p.split(",", 1)]
            initials = " ".join(f"{w[0]}." for w in first.split() if w)
            formatted.append(f"{initials} {last}" if initials else last)
        else:
            formatted.append(p)
    if len(formatted) == 0:
        return "Anonymous"
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) <= 3:
        return ", ".join(formatted[:-1]) + ", and " + formatted[-1]
    return f"{formatted[0]} et al."


def _escape_xml(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class CitationManager:
    """Tracks citation order and renders clean IEEE/NeurIPS numeric references."""

    def __init__(self, bib_path: Path) -> None:
        self.entries = load_bibtex(bib_path)
        self._order: list[str] = []
        self._key_to_num: dict[str, int] = {}

    def cite(self, *keys: str) -> str:
        """Register one or more citation keys and return formatted `[1, 2]` string."""
        nums: list[int] = []
        for k in keys:
            if k not in self.entries:
                raise KeyError(f"Undefined citation key '{k}' (not in references.bib)")
            if k not in self._key_to_num:
                self._order.append(k)
                self._key_to_num[k] = len(self._order)
            nums.append(self._key_to_num[k])
        nums_sorted = sorted(set(nums))
        # Collapse consecutive ranges of >=3 e.g. [1–3]
        parts: list[str] = []
        i = 0
        while i < len(nums_sorted):
            start = nums_sorted[i]
            end = start
            while i + 1 < len(nums_sorted) and nums_sorted[i + 1] == end + 1:
                end = nums_sorted[i + 1]
                i += 1
            if end - start >= 2:
                parts.append(f"{start}–{end}")
            elif end == start + 1:
                parts.append(f"{start}, {end}")
            else:
                parts.append(str(start))
            i += 1
        return "[" + ", ".join(parts) + "]"

    def cite_all_remaining(self, keys: Iterable[str]) -> None:
        for k in keys:
            self.cite(k)

    def format_entry_markup(self, key: str) -> str:
        """Render a single numbered reference entry in ReportLab XML markup."""
        e = self.entries[key]
        num = self._key_to_num[key]
        f = e.fields
        authors = _escape_xml(_format_authors(f.get("author", "")))
        title = _escape_xml(f.get("title", ""))
        year = _escape_xml(f.get("year", ""))

        venue_parts: list[str] = []
        if "booktitle" in f:
            venue_parts.append(f"<i>{_escape_xml(f['booktitle'])}</i>")
        elif "journal" in f:
            j = f"<i>{_escape_xml(f['journal'])}</i>"
            if "volume" in f:
                j += f", vol. {_escape_xml(f['volume'])}"
            if "number" in f:
                j += f", no. {_escape_xml(f['number'])}"
            if "pages" in f:
                j += f", pp. {_escape_xml(f['pages'])}"
            venue_parts.append(j)
        elif "institution" in f:
            inst = _escape_xml(f["institution"])
            if "number" in f:
                inst += f", {_escape_xml(f['number'])}"
            venue_parts.append(inst)
        elif "publisher" in f:
            venue_parts.append(_escape_xml(f["publisher"]))
        elif "howpublished" in f:
            venue_parts.append(_escape_xml(f["howpublished"]))

        if "eprint" in f:
            venue_parts.append(f"arXiv:{_escape_xml(f['eprint'])}")
        elif "doi" in f:
            venue_parts.append(f"doi:{_escape_xml(f['doi'])}")
        elif "url" in f and not venue_parts:
            venue_parts.append(_escape_xml(f["url"]))

        venue_str = ", ".join(venue_parts)
        tail = f" {venue_str}, {year}." if venue_str else f" {year}."
        return f"<b>[{num}]</b> {authors}. {title}.{tail}"

    def ordered_keys(self) -> list[str]:
        return list(self._order)
