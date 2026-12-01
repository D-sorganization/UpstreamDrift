---
issue: 16116
summary: "qc trace frame-gap check forgives at most 2 ulp of the largest reported stamp, so exact 60 fps clips no longer read as dropped frames"
dl_state: "in_review"
next_step: "Independent exact-head review by a non-Qwen provider, then arm via automerge_guard"
branch: "qwen/16116-trace-gap-float-tolerance"
---

Branch qwen/16116-trace-gap-float-tolerance. \_check_trace now compares the largest gap against 1/60 s plus a representation allowance of 2 ulp of max(timestamps); the budget itself and the reported dt budget are unchanged. TDD red first: exact 60 fps clip failed with detail gap s 0.01667 outside 0..0.01667. Validation: 56 tests green in tests/unit/qc and tests/unit/tools/qc_gates, ruff check+format clean, mypy pre-push hook passed, bandit clean, 8/8 mutation battery caught (revert, loose absolute, half-ulp, ulp-at-gap, unbounded, dt-widened, frozen-allowed, min-gap). Blockers: none known; review independence requires a non-Qwen verdict.
