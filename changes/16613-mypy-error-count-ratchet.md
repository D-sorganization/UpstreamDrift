---
issue: 16613
summary: "Add scoped mypy error-count ratchet for src/api, src/sim_run and typed shared packages, wired into ci-standard; split from #16620"
dl_state: "in_review"
next_step: "Independent exact-head review, then merge queue (not self-armed)"
branch: "fix/16613-mypy-error-ratchet"
paths: "scripts/ci/check_mypy_error_count_ratchet.py,scripts/config/mypy_error_count_ratchet.json,tests/unit/scripts/test_check_mypy_error_count_ratchet.py,.github/workflows/ci-standard.yml"
---
