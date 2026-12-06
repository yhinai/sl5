"""External baselines & out-of-distribution (OOD) generalization modules for SL5-Verify.

Contains:
- fetch_ood_sources: Reproducible downloader & SHA-256 manifest builder for
  Threagile (MIT) and the 2019 Trail of Bits / CNCF Kubernetes Threat Model.
- threagile_baseline: FacilityIR -> Threagile YAML adapter, faithful 42-rule
  deterministic evaluator grounded in fetched Go rule sources, and whole-facility
  coverage/sabotage gap scorer.
- k8s_ood_eval: 2019 Kubernetes Threat Model FacilityIR encoding, 17-finding
  ground truth loader, and Single-Pass LLM vs. Z3/NetworkX-assisted hybrid runner.
"""
