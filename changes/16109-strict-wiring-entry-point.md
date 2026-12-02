---
issue: 16109
summary: "native_viewer_export verifies strict exporter wiring at the run_export entry point and aborts on a legacy grip or norm_share fallback."
dl_state: "in_review"
next_step: "Independent non-Qwen exact-head review of the wired entry point; telemetry sidecar stays sequenced behind closed-loop grip projection."
branch: "qwen/16109-1819"
---

Branch qwen/16109-1819. Adds src/tools/qc_gates/export_wiring.py with ExporterWiring plus verify_export_wiring, wires it into run_export and the new --strict-wiring CLI flag, and adds 12 tests. Validation: 40 tests green across qc_gates and the new file, 4 of 4 mutants caught, ruff, mypy hook, file-size and architecture budgets OK. Blockers: none. Item 4 telemetry sidecar and the qc_gates package init are deliberately out of scope with evidence in the PR body.
