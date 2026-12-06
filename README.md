# SL5-Verify

SL5-Verify checks a structured facility design for missing or inconsistent security controls. It gives the reviewer a rule ID and the affected model records, so they can trace the finding and rerun the check after a design revision.

This is a research prototype developed for the December 2026 Apart Research and Security Level 5 Threat Modelling Hackathon. It uses the [SL5 Standard](https://standard.sl5.org/) as a reference and implements 15 project-defined checks over selected requirements. Results apply to the modeled design and the encoded rules.

## Try the dependency graph

Open [the offline demo](submission/demo_explorer.html) in a browser and select **Open dependency example**. The recorded case `MUT-E4` declares a control whose two prerequisites are missing from the input. Select either prerequisite to see where it was required and how the verifier reported it. Turn on **Compare revised model** to see the saved rerun after both declarations were restored. For a facility review, an assessor would still need evidence that those declarations reflect what is actually implemented.

The [three-minute walkthrough](submission/demo_script_3min.md) covers the original input, the finding, and the revised result.

## What’s built

| Component | What it does |
| --- | --- |
| [Facility model](src/data/ir_schema.py) | Represents modeled assets, zones, flows, personnel, controls, and control claims. |
| [Deterministic verifier](src/verifier/z3_verifier.py) | Uses Z3 and NetworkX to check encoded rules and report the affected model records. |
| [Certificate checker](src/verifier/tcb_checker.py) | Checks certificate integrity and supported witness properties independently of the solver. |
| [Dependency explorer](src/viz/build_demo_explorer.py) | Connects control claims to declared assumptions, the verifier’s prerequisite map, and saved findings. |
| [Audit CLI](src/cli/sl5_verify_cli.py) | Runs model checks locally and exports findings in text, JSON, or SARIF. |
| [Evaluation](results/summary/) | Summarizes the frozen benchmark, baseline comparisons, and exploratory document-to-model experiments. |

## Results and current status

- The verifier classified **36 of 36 simulated cases** correctly, including 30 with planted issues and six clean cases. Mean verification time was **18.1 ms** per structured input. [Saved verifier results](results/exp0_deterministic/z3_exp2_results.json)
- **Gemini 2.5 Pro** classified **35 of 36** in one full-suite judge run. The one-case difference does not establish an accuracy advantage. The timing above excludes input preparation and review. [Benchmark comparison](results/summary/exp2_table.csv)
- In the exploratory document-to-model experiment, **67 of 72 runs** were faithfully verified, four were flagged for review, and one was silently misclassified. Some other model runs remain partial. [Translation results](results/exp4_upgrades/exp4a_prose_to_ir.json)
- The interactive prototype, benchmark, and judging report are prepared. The report byline and submission confirmation are pending. No independent facility pilot has been completed. [Judging report draft](submission/judging_report_draft.pdf) · [Form abstract](submission/judging_abstract.md)

## Reproduce the deterministic checks

Use Python 3.12 from the repository root. The commands below require no API credentials.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_verifier.py tests/audit/test_verifier_adversarial.py
python -m src.cli.sl5_verify_cli audit data/reference_facility_spec.json \
  --select clean_reference_facility --format text
```

You can rebuild the offline demo with `python -m src.viz.build_demo_explorer`. The checked-in demo contains saved judge comparisons. Rebuilding from this snapshot runs the deterministic checks and uses any per-case judge outputs available locally. Aggregate comparisons remain available in [the benchmark tables](results/summary/).

See [the research design](DESIGN.md) for the model and evaluation protocol, [the sprint log](PROGRESS.md) for historical implementation checkpoints, and [the dataset manifest](data/manifest.json) for source provenance.

This snapshot contains the processed fixtures, recorded deterministic outputs, and aggregate model comparisons. The manifests identify the original data sources. The [data acquisition scripts](src/data/fetch_raw.py) and [out-of-domain acquisition script](src/ood/fetch_ood_sources.py) are available for reproducing the broader source-level checks.

## Where it needs to go

1. **Trace findings to original documents.** Extend the model fields shown today with a document version, source location, and reviewer confirmation. Treat missing evidence and conflicting evidence as separate outcomes.
2. **Run an independent pilot.** Give reviewers a sanitized design authored independently of the SL5-Verify team, then compare manual and tool-assisted review for confirmed findings, false alarms, and total time including input preparation.
3. **Check design revisions.** Report newly introduced and resolved findings and identify which control claims depend on a revised input.
4. **Expand the evaluation.** Freeze a held-out suite with independently written cases and compare completed, repeated runs under the same scoring rules.
