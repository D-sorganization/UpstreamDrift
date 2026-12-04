---
issue: 16066
summary: "Add Stage B3 PR 1 fresh-process production export harness, driver_v2_bundle SHA-256 pinning, and anti-mock QC ratchet."
---

Adds `src/tools/qc_gates/production_harness.py` with SHA-256 pinning for `driver_v2_bundle.npz`, `run_production_export(...)` fresh-subprocess verification, and `scan_tests_for_mock_only_qc(...)` anti-mock QC ratchet.
