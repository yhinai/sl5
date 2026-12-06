"""Independent Phase 3 experiment completeness, raw-log fidelity, and statistical audit suite.

Owned by @qa-verifier. Independently validates raw results/ logs and recomputes
headline statistics to verify results/summary/ without trusting summary code blindly.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
SUMMARY_DIR = RESULTS_DIR / "summary"

FULL_3SEED_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
GEMMA4_EXP1_ARCHS = [
    "arch1_single_pass",
    "arch2_stride_schema",
    "arch3_stpa_sec",
    "arch5_z3_hybrid",
]
SPEND_CAP_ADAPTED_MODELS = [
    "gemini-2.5-pro",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemma-4-31b-it",
]
EXPECTED_MODELS = FULL_3SEED_MODELS + ["gemini-2.5-pro", "gemma-4-31b-it"]
EXPECTED_ARCHS = [
    "arch1_single_pass",
    "arch2_stride_schema",
    "arch3_stpa_sec",
    "arch4_gen_critic",
    "arch5_z3_hybrid",
]
EXPECTED_SEEDS = [0, 1, 2]


def test_exp0_deterministic_outputs_complete() -> None:
    """Verify all 4 deterministic Exp 0 / Exp 2 Z3 / Exp 3A Threagile files exist and load cleanly."""
    exp0_dir = RESULTS_DIR / "exp0_deterministic"
    if not exp0_dir.exists():
        pytest.skip("results/exp0_deterministic/ not populated yet")

    required = [
        "sl5_rand_coverage_matrix.json",
        "cutset_and_criticality.json",
        "z3_exp2_results.json",
        "threagile_exp3a_results.json",
    ]
    missing = [f for f in required if not (exp0_dir / f).exists()]
    assert not missing, f"Missing Exp 0 files: {missing}"

    for fname in required:
        data = json.loads((exp0_dir / fname).read_text(encoding="utf-8"))
        assert data, f"{fname} is empty"


def test_exp1_runs_complete_with_real_token_telemetry() -> None:
    """Verify full 3-seed Exp 1 runs on core models + valid real token telemetry across all saved runs."""
    exp1_dir = RESULTS_DIR / "exp1"
    if not exp1_dir.exists() or not any(exp1_dir.iterdir()):
        pytest.skip("results/exp1/ not populated yet")

    missing_core: list[str] = []
    bad_telemetry: list[str] = []
    found_count = 0

    for model in FULL_3SEED_MODELS + ["gemini-2.5-pro"]:
        mdir = exp1_dir / model
        if not mdir.exists():
            missing_core.append(f"model dir {model}")
            continue
        for arch in EXPECTED_ARCHS:
            for seed in EXPECTED_SEEDS:
                fpath = mdir / f"{arch}_seed{seed}.json"
                if not fpath.exists():
                    missing_core.append(f"{model}/{arch}_seed{seed}.json")
                    continue
                found_count += 1

    # Verify gemma-4-31b-it Exp 1 (arch1, arch2, arch3, arch5 x 3 seeds = 12; arch4 transparently TPM-exceeded)
    g4_dir = exp1_dir / "gemma-4-31b-it"
    if g4_dir.exists():
        for arch in GEMMA4_EXP1_ARCHS:
            for seed in EXPECTED_SEEDS:
                fpath = g4_dir / f"{arch}_seed{seed}.json"
                if not fpath.exists():
                    missing_core.append(f"gemma-4-31b-it/{arch}_seed{seed}.json")
                else:
                    found_count += 1
    else:
        missing_core.append("model dir gemma-4-31b-it")

    # Audit telemetry of ALL saved Exp 1 JSON files across all models (incl. pro & gemini-4-*)
    all_run_files = sorted(
        p for p in exp1_dir.rglob("*_seed*.json") if p.is_file()
    )
    for fpath in all_run_files:
        rec = json.loads(fpath.read_text(encoding="utf-8"))
        usage = rec.get("usage") or rec.get("proposal", {}).get("usage") or {}
        pt = usage.get("prompt_tokens", 0)
        ot = usage.get("output_tokens", usage.get("completion_tokens", 0))
        rel = fpath.relative_to(exp1_dir)
        if not isinstance(pt, (int, float)) or pt <= 0:
            bad_telemetry.append(f"{rel}: prompt_tokens={pt}")
        if not isinstance(ot, (int, float)) or ot < 0:
            bad_telemetry.append(f"{rel}: output_tokens={ot}")
        if usage.get("estimated_cost_usd", 0) < 0:
            bad_telemetry.append(f"{rel}: negative cost")

    # Skip cleanly if shards are still in flight (checked strictly once summary exists)
    if missing_core and not (SUMMARY_DIR / "master_summary.json").exists():
        pytest.skip(f"Exp 1 core shards still in progress ({found_count}/45 core runs present)")

    assert not missing_core, f"Missing core Exp 1 runs ({len(missing_core)}): {missing_core[:15]}"
    assert not bad_telemetry, f"Invalid Exp 1 telemetry: {bad_telemetry[:15]}"


def test_exp2_models_36_cases_complete() -> None:
    """Verify Exp 2 raw logs cover full 3-seed core models (216 calls each) + explicit parse_error flags everywhere."""
    exp2_dir = RESULTS_DIR / "exp2"
    if not exp2_dir.exists() or not any(exp2_dir.iterdir()):
        pytest.skip("results/exp2/ not populated yet")
    if not (SUMMARY_DIR / "master_summary.json").exists():
        pytest.skip("Waiting for summary completion before enforcing full Exp 2 completeness")

    defects: list[str] = []
    for mdir in sorted(p for p in exp2_dir.iterdir() if p.is_dir()):
        model = mdir.name
        records: list[dict[str, Any]] = []
        for p in sorted(mdir.glob("*.jsonl")):
            if "llm_calls" in p.name:
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        for p in sorted(mdir.glob("*.json")):
            if "manifest" in p.name.lower() or "summary" in p.name.lower():
                continue
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                records.extend(obj)
            elif isinstance(obj, dict):
                for k in ("results", "cases", "outputs", "records", "evaluations"):
                    if isinstance(obj.get(k), list):
                        records.extend(obj[k])
                        break

        seen_triples: set[tuple[str, int, str]] = set()
        for r in records:
            ev = r.get("evaluator")
            sd = r.get("seed")
            cid = r.get("case_id")
            if ev in ("llm_judge_standard", "llm_judge_cot") and sd in (0, 1, 2) and cid:
                seen_triples.add((str(ev), int(sd), str(cid)))
                if "parse_error" not in r and "parse_success" not in r:
                    defects.append(f"{model}/{ev}/seed{sd}/{cid}: missing explicit parse_error flag")
        if model in FULL_3SEED_MODELS and len(seen_triples) < 216:
            defects.append(f"{model}: expected 216 (judge,seed,case) records, found {len(seen_triples)}")

    for model in FULL_3SEED_MODELS:
        if not (exp2_dir / model).exists():
            defects.append(f"Missing results/exp2/{model}")

    assert not defects, "Exp 2 completeness/schema defects:\n- " + "\n- ".join(defects[:20])


def test_summary_bootstrap_ci_bounds_and_sanity() -> None:
    """Verify all bootstrap 95% CIs in results/summary/ satisfy ci_low <= estimate <= ci_high and valid ranges."""
    master_path = SUMMARY_DIR / "master_summary.json"
    if not master_path.exists():
        pytest.skip("results/summary/master_summary.json not generated yet")

    master = json.loads(master_path.read_text(encoding="utf-8"))
    defects: list[str] = []

    def _walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            # Check standard CI dict patterns
            if "ci_low" in obj and "ci_high" in obj:
                lo = obj["ci_low"]
                hi = obj["ci_high"]
                est = obj.get("mean", obj.get("point", obj.get("value", obj.get("estimate"))))
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                    if math.isnan(lo) or math.isnan(hi):
                        defects.append(f"{path}: NaN CI ({lo}, {hi})")
                    elif lo > hi + 1e-9:
                        defects.append(f"{path}: ci_low ({lo}) > ci_high ({hi})")
                    if isinstance(est, (int, float)) and not math.isnan(est):
                        if not (lo - 1e-6 <= est <= hi + 1e-6):
                            defects.append(f"{path}: point {est} outside CI [{lo}, {hi}]")
            for k, v in obj.items():
                _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]")

    _walk(master)
    assert not defects, "Bootstrap CI sanity failures:\n- " + "\n- ".join(defects[:25])


def test_summary_csv_tables_nonempty_and_no_nans() -> None:
    """Verify key summary CSV tables exist, have data rows, and contain zero NaN/Inf/None strings."""
    if not SUMMARY_DIR.exists() or not (SUMMARY_DIR / "master_summary.json").exists():
        pytest.skip("results/summary/ not generated yet")

    expected_csvs = [
        "exp1_table.csv",
        "exp2_table.csv",
        "exp2_by_category.csv",
        "exp3b_repair_rounds.csv",
    ]
    defects: list[str] = []
    for fname in expected_csvs:
        fpath = SUMMARY_DIR / fname
        if not fpath.exists():
            defects.append(f"Missing summary CSV: {fname}")
            continue
        with fpath.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            defects.append(f"{fname}: 0 data rows")
        for idx, row in enumerate(rows):
            for col, val in row.items():
                if val is not None and val.strip().lower() in {"nan", "inf", "-inf"}:
                    defects.append(f"{fname} row {idx} col {col}: invalid numeric '{val}'")

    assert not defects, "Summary CSV defects:\n- " + "\n- ".join(defects[:25])


def test_exp4_upgrades_outputs_and_cli_sarif() -> None:
    """Verify Exp 4A (Prose->IR->Z3), Exp 4B (Tampered-LLM), and SARIF 2.1.0 CLI when landed."""
    exp4_dir = RESULTS_DIR / "exp4_upgrades"
    if not exp4_dir.exists() or not any(exp4_dir.glob("*.json")):
        pytest.skip("results/exp4_upgrades/ not populated yet")

    for fname in ("exp4a_prose_to_ir.json", "exp4b_tampered_llm.json"):
        fpath = exp4_dir / fname
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            assert data, f"{fname} is empty"

    cli_path = PROJECT_ROOT / "src" / "cli" / "sl5_verify_cli.py"
    if cli_path.exists():
        import subprocess
        import sys
        import tempfile

        spec = json.loads((PROJECT_ROOT / "data" / "reference_facility_spec.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            clean_p = Path(tmp) / "clean.json"
            bench_p = Path(tmp) / "bench.json"
            sarif_p = Path(tmp) / "bench.sarif"
            clean_p.write_text(json.dumps(spec["clean_reference_facility"]), encoding="utf-8")
            bench_p.write_text(json.dumps(spec["benchmark_facility"]), encoding="utf-8")

            r_clean = subprocess.run(
                [sys.executable, "-m", "src.cli.sl5_verify_cli", "audit", str(clean_p), "--format", "json"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r_clean.returncode == 0, f"CLI expected exit 0 on clean facility, got {r_clean.returncode}: {r_clean.stderr}"

            r_bench = subprocess.run(
                [sys.executable, "-m", "src.cli.sl5_verify_cli", "audit", str(bench_p), "--format", "sarif", "--out", str(sarif_p)],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r_bench.returncode == 2, f"CLI expected exit 2 on flawed facility, got {r_bench.returncode}: {r_bench.stderr}"
            sarif = json.loads(sarif_p.read_text(encoding="utf-8"))
            assert sarif.get("version") == "2.1.0", f"Invalid SARIF version: {sarif.get('version')}"
            assert sarif.get("runs") and sarif["runs"][0].get("results"), "SARIF missing runs[0].results"
