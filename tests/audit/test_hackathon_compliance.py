"""Independent hackathon compliance, security hygiene, and static code audit checks.

Owned by @qa-verifier. Read-only on all other project files.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".csv",
    ".tsv",
    ".tex",
    ".sh",
    ".toml",
    ".cfg",
    ".ini",
    ".html",
    ".js",
}

SECRET_PATTERNS = [
    ("Google/Gemini API Key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("OpenAI/Anthropic-style Secret Key", re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b")),
    ("Private Key Header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


def _iter_project_files(root: Path = PROJECT_ROOT) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in TEXT_EXTENSIONS:
                files.append(fpath)
    return sorted(files)


def test_no_api_key_or_secret_leaks_on_disk() -> None:
    """Verify no live API keys or secret tokens appear anywhere in workspace files."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    violations: list[str] = []

    for fpath in _iter_project_files():
        # Skip raw third-party downloaded archives if huge (>5MB)
        if fpath.stat().st_size > 5 * 1024 * 1024:
            continue
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel = fpath.relative_to(PROJECT_ROOT)
        if env_key and len(env_key) >= 12 and env_key in text:
            violations.append(f"{rel}: contains literal GEMINI_API_KEY value")

        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                # Allow regex definitions inside this audit file itself
                if fpath.resolve() == Path(__file__).resolve():
                    continue
                violations.append(f"{rel}: matched {label} pattern")

    assert not violations, "Secret/API key leak detected:\n" + "\n".join(violations)


def test_no_waf_bypass_against_blocked_domains() -> None:
    """Ensure source scripts do not attempt HTTP 403/WAF bypasses against rand.org or nsa.gov."""
    src_dir = PROJECT_ROOT / "src"
    if not src_dir.exists():
        pytest.skip("src/ not populated yet")

    py_files = sorted(src_dir.rglob("*.py"))
    if not py_files:
        pytest.skip("No Python files in src/ yet")

    violations: list[str] = []
    direct_blocked_url = re.compile(r"https?://(www\.)?(rand\.org|nsa\.gov)\b", re.IGNORECASE)

    for fpath in py_files:
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        rel = fpath.relative_to(PROJECT_ROOT)
        tree = ast.parse(text, filename=str(fpath))
        for node in ast.walk(tree):
            # Flag HTTP client calls targeting blocked domains
            if isinstance(node, ast.Call):
                call_src = ast.get_source_segment(text, node) or ""
                if any(k in call_src.lower() for k in ("get(", "post(", "urlopen(", "request(", "fetch(")):
                    if direct_blocked_url.search(call_src):
                        violations.append(f"{rel}:{node.lineno}: HTTP call targets WAF-blocked domain")
            # Flag dict entries like {"url": "https://www.rand.org/..."} inside source fetch lists
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if (
                        isinstance(k, ast.Constant)
                        and isinstance(k.value, str)
                        and k.value.lower() in {"url", "source_url", "endpoint"}
                        and isinstance(v, ast.Constant)
                        and isinstance(v.value, str)
                        and direct_blocked_url.search(v.value)
                    ):
                        # Only flag if the file imports an HTTP client
                        if any(mod in text for mod in ("import httpx", "import requests", "import urllib")):
                            violations.append(
                                f"{rel}:{v.lineno}: source URL dict targets WAF-blocked domain: {v.value}"
                            )

    assert not violations, "Blocked-domain fetch violation:\n" + "\n".join(violations)


def test_no_silent_exception_swallowing_in_src() -> None:
    """AST audit: disallow bare except or silent `except ...: pass` in src/."""
    src_dir = PROJECT_ROOT / "src"
    py_files = sorted(src_dir.rglob("*.py")) if src_dir.exists() else []
    if not py_files:
        pytest.skip("No Python files in src/ yet")

    violations: list[str] = []
    for fpath in py_files:
        # Skip test files under src/ if any
        if fpath.name.startswith("test_"):
            continue
        text = fpath.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(fpath))
        rel = fpath.relative_to(PROJECT_ROOT)

        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    violations.append(f"{rel}:{node.lineno}: bare `except:` forbidden")
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    exc_src = ast.get_source_segment(text, node.type) if node.type else ""
                    # Allow narrow typed JSONDecodeError fallback inside parser cascades,
                    # forbid broad Exception/BaseException silent swallowing.
                    if exc_src in ("", "Exception", "BaseException"):
                        violations.append(
                            f"{rel}:{node.lineno}: silent `except {exc_src or ''}: pass` forbidden"
                        )

    assert not violations, "Silent exception swallowing detected:\n" + "\n".join(violations)


def test_no_env_or_api_key_printing_in_src() -> None:
    """AST audit: ensure src/ never prints or logs GEMINI_API_KEY or os.environ."""
    src_dir = PROJECT_ROOT / "src"
    py_files = sorted(src_dir.rglob("*.py")) if src_dir.exists() else []
    if not py_files:
        pytest.skip("No Python files in src/ yet")

    violations: list[str] = []
    for fpath in py_files:
        text = fpath.read_text(encoding="utf-8")
        rel = fpath.relative_to(PROJECT_ROOT)
        for lineno, line in enumerate(text.splitlines(), start=1):
            lowered = line.lower()
            if any(fn in lowered for fn in ("print(", "logger.", "logging.")):
                if "gemini_api_key" in lowered or "os.environ" in lowered:
                    # Allow error message saying "GEMINI_API_KEY is not set" without printing value
                    if "not set" in lowered or "missing" in lowered:
                        continue
                    violations.append(f"{rel}:{lineno}: potential API key / env logging: {line.strip()}")

    assert not violations, "Potential API key printing/logging:\n" + "\n".join(violations)


def test_design_md_phase1_compliance() -> None:
    """Verify DESIGN.md satisfies all Phase 1 hackathon & methodological requirements."""
    design_path = PROJECT_ROOT / "DESIGN.md"
    if not design_path.exists():
        pytest.skip("DESIGN.md not created yet")

    text = design_path.read_text(encoding="utf-8")
    lower = text.lower()

    # Each entry is (label, list_of_keyword_groups) where every group requires >=1 match
    required_elements: dict[str, list[tuple[str, ...]]] = {
        "Theory of Change": [("theory of change",)],
        "Pre-registered RQs / Hypotheses": [("research question", "rq1", "hypothes")],
        "Whole-Facility IR schema": [("facilityir", "ir"), ("zone",), ("control",)],
        "5 Architectures in Exp 1": [
            ("single-pass", "single_pass"),
            ("stride",),
            ("stpa",),
            ("critic",),
            ("z3",),
        ],
        "Slop & Sabotage Exp 2": [("slop",), ("sabotage",), ("judge",)],
        "Bootstrap / Statistical rigor": [("bootstrap",), ("95%",)],
        "8-page budget": [("8 page", "8-page", "<= 8", "≤ 8")],
        "Abstract word budget (150-250)": [("150",), ("250",), ("abstract",)],
        "Required Appendices (Limitations/Dual-Use & LLM Usage)": [
            ("dual-use",),
            ("limitation",),
            ("llm usage",),
        ],
        "Defensive framing & private repo": [("defensive",), ("private",)],
    }

    missing: list[str] = []
    for label, groups in required_elements.items():
        absent_groups = [
            "/".join(g) for g in groups if not any(kw in lower for kw in g)
        ]
        if absent_groups:
            missing.append(f"{label} (missing: {', '.join(absent_groups)})")

    assert not missing, "DESIGN.md is missing required elements:\n- " + "\n- ".join(missing)
