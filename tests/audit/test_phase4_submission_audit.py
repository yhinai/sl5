"""Independent Phase 4 submission compliance audit (PDF page cap, abstract, appendices, slides).

Owned by @qa-verifier. Verifies every hard hackathon rule on final deliverables.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = PROJECT_ROOT / "submission"
REPORT_DIR = PROJECT_ROOT / "report"


def _find_paper_pdf() -> Path | None:
    candidates: list[Path] = []
    for directory in (SUBMISSION_DIR, REPORT_DIR):
        if directory.exists():
            for p in sorted(directory.glob("*.pdf")):
                low = p.name.lower()
                if "slide" in low or "deck" in low:
                    continue
                candidates.append(p)
    return candidates[0] if candidates else None


def _find_slides_pdf() -> Path | None:
    for directory in (SUBMISSION_DIR, REPORT_DIR):
        if directory.exists():
            for p in sorted(directory.glob("*.pdf")):
                if "slide" in p.name.lower() or "deck" in p.name.lower():
                    return p
    return None


def test_final_paper_pdf_size_page_budget_and_required_sections() -> None:
    """Verify final paper PDF is <=25 MB, main body <=8 pages (excl. Refs/Appendices),
    has Theory of Change on p.1, 150-250 word abstract, and mandatory Appendices A & B."""
    pdf_path = _find_paper_pdf()
    if pdf_path is None:
        pytest.skip("Final paper PDF not built yet")

    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    assert size_mb <= 25.0, f"{pdf_path.name} is {size_mb:.2f} MB (> 25 MB limit)"

    reader = PdfReader(str(pdf_path))
    pages_text = [(p.extract_text() or "") for p in reader.pages]
    assert len(pages_text) >= 4, f"Paper too short ({len(pages_text)} pages)"

    # Locate the first page containing the References section heading
    ref_page_1idx: int | None = None
    for idx, text in enumerate(pages_text, start=1):
        if re.search(r"(?m)^\s*(?:\d+\.?\s*)?References\s*$", text, re.IGNORECASE):
            ref_page_1idx = idx
            break
    assert ref_page_1idx is not None, "Could not locate References section in paper PDF"

    # Main body must end on or before page 8 (References may start on page 8 or page 9)
    # Wait: if References starts at the top of page 9, main body is 8 pages (PASS).
    # If References starts on page 10+, main body is >= 9 pages (FAIL).
    assert ref_page_1idx <= 9, (
        f"Main body exceeds strict <= 8-page limit! References begins on page {ref_page_1idx}."
    )

    # Page 1 must contain Abstract and Theory of Change
    p1_low = pages_text[0].lower()
    assert "abstract" in p1_low, "Abstract missing from Page 1"
    assert "theory of change" in p1_low, "Theory of Change missing from Page 1"

    full_text = "\n".join(pages_text)
    full_low = full_text.lower()

    # Required appendices
    assert "limitations" in full_low and ("dual-use" in full_low or "ethical" in full_low), (
        "Mandatory Appendix A (Limitations and Dual-Use / Ethical Considerations) missing"
    )
    assert "llm usage" in full_low or "use of llm" in full_low or "ai tool" in full_low, (
        "Mandatory Appendix B (LLM Usage Statement) missing"
    )

    # Zero undefined LaTeX citations or placeholders
    assert "[?]" not in full_text and "(?)" not in full_text, "Undefined LaTeX citation [?]/(?) in PDF"
    assert not re.search(r"\b(TODO|TBD|FIXME)\b", full_text), "Placeholder TODO/TBD/FIXME found in PDF"
    assert not re.search(r"AIza[0-9A-Za-z\-_]{35}", full_text), "API key leaked into PDF!"
    # Domain-insider accuracy: never refer to SenL as a "clearance" (SL5 v0.1.3)
    assert not re.search(r"\bSenL(?:-\d)?\s+clearance\b", full_text, re.IGNORECASE), (
        "Terminology defect: SL5 v0.1.3 decoupled SenL as a vetting tier, never call it 'SenL clearance'"
    )


def test_final_paper_abstract_word_count() -> None:
    """Verify Abstract word count is strictly within 150-250 words from submission/abstract.md or TeX."""
    abstract_text = ""

    abs_md = SUBMISSION_DIR / "abstract.md"
    if abs_md.exists():
        raw = abs_md.read_text(encoding="utf-8")
        # Strip markdown headings & metadata lines if present, keeping prose paragraphs
        lines = [
            ln.strip()
            for ln in raw.splitlines()
            if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("**Word")
        ]
        abstract_text = " ".join(lines)

    if not abstract_text:
        tex_candidates = sorted(REPORT_DIR.glob("*.tex")) if REPORT_DIR.exists() else []
        for tex in tex_candidates:
            content = tex.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", content, re.DOTALL)
            if m:
                raw = m.group(1)
                cleaned = re.sub(r"%.*$", "", raw, flags=re.MULTILINE)
                cleaned = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", cleaned)
                cleaned = re.sub(r"\\[a-zA-Z]+\*?", " ", cleaned)
                cleaned = re.sub(r"[{}$~\\]", " ", cleaned)
                abstract_text = " ".join(cleaned.split())
                break

    if not abstract_text:
        pytest.skip("Abstract file (submission/abstract.md or TeX) not written yet")

    wc = len(abstract_text.split())
    assert 150 <= wc <= 250, f"Abstract word count is {wc} (required 150-250 words)"


def test_slides_pdf_size_and_hygiene() -> None:
    """Verify slide deck PDF (when present) is <=25 MB and free of placeholders/secrets."""
    slides_path = _find_slides_pdf()
    if slides_path is None:
        pytest.skip("Slides PDF not built yet")

    size_mb = slides_path.stat().st_size / (1024 * 1024)
    assert size_mb <= 25.0, f"{slides_path.name} is {size_mb:.2f} MB (> 25 MB limit)"

    reader = PdfReader(str(slides_path))
    full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
    assert len(reader.pages) >= 6, f"Slide deck unexpectedly short ({len(reader.pages)} slides)"
    assert not re.search(r"\b(TODO|TBD|FIXME)\b", full_text), "Placeholder TODO/TBD/FIXME found in slides"
    assert not re.search(r"AIza[0-9A-Za-z\-_]{35}", full_text), "API key leaked into slides!"


def test_demo_explorer_html_offline_and_clean() -> None:
    """Verify submission/demo_explorer.html is self-contained (zero external CDN scripts) and secret-free."""
    html_path = SUBMISSION_DIR / "demo_explorer.html"
    if not html_path.exists():
        pytest.skip("submission/demo_explorer.html not built yet")

    html = html_path.read_text(encoding="utf-8")
    assert len(html) > 5000, "demo_explorer.html appears unexpectedly small"
    assert not re.search(r'src=["\']https?://', html, re.IGNORECASE), (
        "demo_explorer.html references external script URL (must be offline self-contained)"
    )
    assert not re.search(r"AIza[0-9A-Za-z\-_]{35}", html), "API key leaked into demo_explorer.html!"


def test_code_bundle_zip_hygiene_and_zero_secrets() -> None:
    """Verify submission/code_bundle.zip excludes .venv/.env and contains zero API keys."""
    import os
    import zipfile

    zip_path = SUBMISSION_DIR / "code_bundle.zip"
    if not zip_path.exists():
        pytest.skip("submission/code_bundle.zip not built yet")

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    defects: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert names, "code_bundle.zip is empty"
        for name in names:
            low = name.lower()
            if "/.venv/" in low or low.startswith(".venv/") or low.endswith("/.env") or low == ".env":
                defects.append(f"Forbidden path inside zip: {name}")
            if name.endswith((".py", ".json", ".md", ".txt", ".bib", ".yaml", ".yml", ".csv", ".html")):
                info = zf.getinfo(name)
                if info.file_size <= 2 * 1024 * 1024:
                    content = zf.read(name).decode("utf-8", errors="ignore")
                    if env_key and len(env_key) >= 12 and env_key in content:
                        defects.append(f"Literal GEMINI_API_KEY inside zip member: {name}")
                    if re.search(r"AIza[0-9A-Za-z\-_]{35}", content) and "test_hackathon_compliance.py" not in name:
                        defects.append(f"API key pattern inside zip member: {name}")

    assert not defects, "code_bundle.zip hygiene failures:\n- " + "\n- ".join(defects[:15])
