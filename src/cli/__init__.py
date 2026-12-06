"""Command-line interface and SARIF 2.1.0 exporter for SL5-Verify.

Uses lazy attribute resolution so `python -m src.cli.sl5_verify_cli` runs
with zero `runpy` RuntimeWarnings on stderr in strict CI/CD pipelines.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "EXIT_ERROR",
    "EXIT_FAIL",
    "EXIT_PASS",
    "SARIF_SCHEMA_URI",
    "SARIF_VERSION",
    "certificate_to_sarif",
    "main",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.cli import sl5_verify_cli

        return getattr(sl5_verify_cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
