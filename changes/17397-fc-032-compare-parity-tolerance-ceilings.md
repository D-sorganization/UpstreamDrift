---
issue: 17397
summary: "FC-032: wire the parity tolerance baseline gate into ci-standard code-quality"
branch: "fix/17397-parity-tolerance-baseline"
paths: "`.github/workflows/ci-standard.yml`, `tests/ci/test_parity_tolerance_baseline_gate_contract.py`, `tests/config/test_validate_parity_capability_matrix.py`"
---

Wires scripts/validate_parity_capability_matrix.py (with the --base-ref baseline check merged in #17404) into ci-standard code-quality, adds a CI contract test pinning the flag to the validator CLI, and adds a fail-closed test for unreadable baseline refs.
