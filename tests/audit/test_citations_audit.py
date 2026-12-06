"""Independent BibTeX & citation integrity audit suite.

Owned by @qa-verifier. Read-only on report/ and research/.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BIB_PATH = PROJECT_ROOT / "report" / "references.bib"

ENTRY_HEADER_RE = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,")
PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|example\.com|placeholder)\b", re.IGNORECASE)


def _parse_bib_entries(text: str) -> list[tuple[str, str, str, int]]:
    """Return list of (entry_type, key, body, start_offset) tuples."""
    entries: list[tuple[str, str, str, int]] = []
    for match in ENTRY_HEADER_RE.finditer(text):
        etype = match.group(1).lower()
        key = match.group(2).strip()
        if etype in {"comment", "preamble", "string"}:
            continue
        start = match.start()
        brace_start = text.find("{", match.start())
        depth = 0
        end = brace_start
        for i in range(brace_start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        entries.append((etype, key, text[start:end], start))
    return entries


def test_bibtex_syntax_unique_keys_and_required_fields() -> None:
    """Verify report/references.bib has balanced braces, unique keys, and required fields."""
    if not BIB_PATH.exists():
        pytest.skip("report/references.bib not created yet")

    text = BIB_PATH.read_text(encoding="utf-8")
    assert text.count("{") == text.count("}"), "Unbalanced curly braces in references.bib"

    entries = _parse_bib_entries(text)
    assert len(entries) >= 10, f"Expected >= 10 BibTeX entries, got {len(entries)}"

    keys = [k for _, k, _, _ in entries]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, f"Duplicate BibTeX keys: {dupes}"

    defects: list[str] = []
    for etype, key, body, start in entries:
        lower = body.lower()
        for req in ("author", "title", "year"):
            if not re.search(rf"\b{req}\s*=", lower):
                defects.append(f"{key} (@{etype}): missing required field '{req}'")
        if PLACEHOLDER_RE.search(body):
            defects.append(f"{key}: contains placeholder token")

        # Check for verified_url comment immediately above or inside entry, or url/doi/eprint field
        preceding = text[max(0, start - 400) : start]
        has_verified_comment = "verified_url:" in preceding.lower() or "verified_url:" in lower
        has_url_field = bool(re.search(r"\b(url|doi|eprint)\s*=", lower))
        if not (has_verified_comment or has_url_field):
            defects.append(f"{key}: missing % verified_url: comment and url/doi/eprint field")

    assert not defects, "BibTeX defects:\n- " + "\n- ".join(defects)


def test_all_report_citations_exist_in_bib() -> None:
    """Verify every \\cite{...} key used in report/*.tex exists in references.bib."""
    if not BIB_PATH.exists():
        pytest.skip("report/references.bib not created yet")

    tex_files = sorted((PROJECT_ROOT / "report").glob("*.tex"))
    if not tex_files:
        pytest.skip("No report/*.tex files yet")

    bib_keys = {k for _, k, _, _ in _parse_bib_entries(BIB_PATH.read_text(encoding="utf-8"))}
    cite_re = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")

    missing: list[str] = []
    for tex in tex_files:
        content = tex.read_text(encoding="utf-8", errors="ignore")
        for m in cite_re.finditer(content):
            for raw_key in m.group(1).split(","):
                k = raw_key.strip()
                if k and k not in bib_keys:
                    missing.append(f"{tex.name}: undefined citation '{k}'")

    assert not missing, "Undefined citations in report:\n- " + "\n- ".join(missing)
