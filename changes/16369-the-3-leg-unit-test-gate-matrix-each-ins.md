---
issue: 16369
summary: "The 3-leg unit-test-gate matrix each installed a Rust toolchain and ran its own maturin --release build of rust_core/upstream-physics, recompiling byte-identical output three times per run inside the legs' setup budget. A new unit-gate-rust-wheel job now builds that one crate once and publishes it as an artifact; each leg downloads it, installs it into its own unit-gate venv and still runs the fail-closed import probe before pytest (#9411 preserved). The builder resolves the same runner expression and Python 3.11 as the legs, because the wheel is a cp311 manylinux binary with no abi3 fallback."
dl_state: "in_review"
next_step: "Independent exact-head review of the PR for #16369, then arm via automerge_guard.py."
title: "Unit-Test-Gate Installs the Upstream-Physics Rust Wheel Built Once"
branch: "chore/unit-gate-rust-wheel-once-16369"
paths: ".github/workflows/ci-standard.yml,tests/ci/test_unit_gate_rust_kernel.py,tests/ci/test_ci_infrastructure.py,docs/development/feedback_controls/CI_RUST_STATE_TURNOVER.md"
---
