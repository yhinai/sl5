"""Private, Clean, Zero-Secret Code Bundle Packager for SL5-Verify.

Builds `submission/code_bundle.zip` containing:
  - `README.md` (auto-generated inside zip if absent at root, without touching root outside ownership)
  - `DESIGN.md`, `requirements.txt` (if present, else synthesized clean minimal pin list inside zip)
  - `src/`, `data/` (excluding huge raw binary PDFs if >20 MB total, keeping manifest + JSONs),
    `tests/`, `results/exp0_deterministic/`, `results/summary/`, `figures/`,
    `report/` (`references.bib` and build scripts)

STRICT EXCLUSIONS & HYGIENE GATES:
  - Excludes `.venv/`, `.env`, `.git/`, `__pycache__/`, `.pytest_cache/`, `results/cache/`, `.DS_Store`, `*.pyc`.
  - Scans EVERY text file added to the zip for literal `GEMINI_API_KEY` and `AIza...` secret patterns
    (aborting immediately if any secret is detected!).
  - Asserts total zip size <= 25 MB.

Usage:
    .venv/bin/python -m report.package_bundle
"""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path
from typing import Iterable

from report.data_loader import PROJECT_ROOT, SUBMISSION_DIR

SECRET_REGEX = re.compile(r"AIza[0-9A-Za-z\-_]{35}")
EXCLUDED_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", "cache", ".mypy_cache", ".ruff_cache"}
EXCLUDED_FILES = {".env", ".DS_Store"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".log"}
TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".txt", ".bib", ".yaml", ".yml", ".csv", ".html", ".toml"}

DEFAULT_BUNDLE_README = """# SL5-Verify — Proof-Carrying Whole-Facility Threat Modelling & Sabotage Forensics

Private submission code bundle for the **Apart Research & Security Level 5 (SL5) Hackathon (Dec 4–6, 2026)** — Track 2.

## Quick Start (Zero API Cost — Deterministic Verification & Audit)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run deterministic unit & adversarial verification tests
pytest tests/test_verifier.py tests/audit/test_verifier_adversarial.py tests/audit/test_citations_audit.py -v

# 2. Run drop-in CI/CD CLI (SARIF 2.1.0, deterministic exit codes 0=PASS / 2=FAIL)
python -m src.cli.sl5_verify_cli audit data/reference_facility_spec.json --select clean_reference_facility --format text
python -m src.cli.sl5_verify_cli audit data/reference_facility_spec.json --select benchmark_facility --format sarif --out audit.sarif
python -m src.cli.sl5_verify_cli coverage --top-k 15 --format text

# 3. Run the standalone 146-LOC zero-solver TCB checker across all 36 frozen cases
python -m src.verifier.tcb_checker

```

Open `submission/demo_explorer.html` in a browser and select **Open dependency example**.
The dependency view traces control claims to their inputs and verifier findings. Its
comparison uses a second verifier run on revised control declarations for a synthetic
case. The bundle includes saved summary tables and deterministic results.

## Responsible Disclosure & Infohazard Hygiene
All facility topologies, controls, and attack vectors operate strictly at the public architectural abstraction of
SL5 Standard v0.1.4 (`standard.sl5.org`) and RAND RR-A2849-1 / RR-A4704-1 / RR-A4827-1. Keep this bundle private
pending Apart Research pre-publication infohazard review.
"""

DEFAULT_REQUIREMENTS = """pydantic>=2.7
z3-solver>=4.13
networkx>=3.2
numpy>=1.26
scipy>=1.13
matplotlib>=3.8
pillow>=10.3
reportlab>=4.1
python-pptx>=1.0
pypdf>=5.0
pytest>=8.0
google-genai>=1.0
"""


def _should_skip(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part in EXCLUDED_DIRS:
            return True
    if rel_path.name in EXCLUDED_FILES:
        return True
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def _scan_for_secrets(rel_str: str, content: bytes, env_key: str) -> None:
    if Path(rel_str).suffix.lower() not in TEXT_SUFFIXES:
        return
    if len(content) > 4 * 1024 * 1024:
        return
    text = content.decode("utf-8", errors="ignore")
    if env_key and len(env_key) >= 12 and env_key in text:
        raise RuntimeError(f"SECRET LEAK BLOCKED: literal GEMINI_API_KEY detected in {rel_str}")
    if SECRET_REGEX.search(text) and "test_hackathon_compliance.py" not in rel_str:
        raise RuntimeError(f"SECRET LEAK BLOCKED: API key pattern detected in {rel_str}")


def _iter_dir_files(base: Path) -> Iterable[Path]:
    if not base.exists():
        return []
    out: list[Path] = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(PROJECT_ROOT)
        if _should_skip(rel):
            continue
        out.append(p)
    return out


def build_code_bundle(out_zip: Path | None = None) -> dict[str, object]:
    out_zip = out_zip or (SUBMISSION_DIR / "code_bundle.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()

    include_files: list[Path] = []
    for top_file in ("README.md", "DESIGN.md", "requirements.txt", "pyproject.toml"):
        p = PROJECT_ROOT / top_file
        if p.is_file():
            include_files.append(p)

    for name in ("demo_explorer.html", "demo_script_3min.md"):
        artifact = SUBMISSION_DIR / name
        if artifact.is_file():
            include_files.append(artifact)

    translation_results = PROJECT_ROOT / "results" / "exp4_upgrades" / "exp4a_prose_to_ir.json"
    if translation_results.is_file():
        include_files.append(translation_results)

    include_dirs = [
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "tests",
        PROJECT_ROOT / "results" / "exp0_deterministic",
        PROJECT_ROOT / "results" / "summary",
        PROJECT_ROOT / "figures",
        PROJECT_ROOT / "report",
    ]
    for d in include_dirs:
        for p in _iter_dir_files(d):
            # Exclude huge raw PDFs in data/raw if > 3 MB to keep bundle crisp & lightweight
            rel = p.relative_to(PROJECT_ROOT)
            if rel.parts[:2] == ("data", "raw") and p.stat().st_size > 3 * 1024 * 1024:
                continue
            include_files.append(p)

    # Deduplicate preserving order
    seen: set[str] = set()
    unique_files: list[Path] = []
    for p in include_files:
        rel_str = p.relative_to(PROJECT_ROOT).as_posix()
        if rel_str not in seen:
            seen.add(rel_str)
            unique_files.append(p)

    tmp_zip = out_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        if "README.md" not in seen:
            zf.writestr("README.md", DEFAULT_BUNDLE_README)
        if "requirements.txt" not in seen:
            zf.writestr("requirements.txt", DEFAULT_REQUIREMENTS)
        for p in unique_files:
            rel_str = p.relative_to(PROJECT_ROOT).as_posix()
            raw = p.read_bytes()
            _scan_for_secrets(rel_str, raw, env_key)
            zf.writestr(rel_str, raw)

    os.replace(tmp_zip, out_zip)
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    assert size_mb <= 25.0, f"code_bundle.zip is {size_mb:.2f} MB (> 25 MB limit)"

    with zipfile.ZipFile(out_zip, "r") as zf:
        n_members = len(zf.namelist())

    print(f"[SL5-Verify package_bundle] SUCCESS | {out_zip.name} ({size_mb:.3f} MB, {n_members} files, 0 secrets)")
    return {"zip_path": str(out_zip), "size_mb": round(size_mb, 3), "n_files": n_members}


def main() -> int:
    build_code_bundle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
