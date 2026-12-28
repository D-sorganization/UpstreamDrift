---
issue: 17745
summary: "Compare Two Swings gains measure_threshold_spans, which reports how long consecutive recorded samples stayed at or above each fraction of a marked sample's own reading on both sides, separating observed spans from unresolved crossings and a lone sample from a measured duration (#17745)."
dl_state: "in_review"
next_step: "Independent exact-head review by a non-Qwen lane, then arm via safe_arm_pr.py. The panel toggle stays open on #17745."
branch: "feat/upstreamdrift-17745-live"
paths: "src/shared/python/swing_comparison/threshold_spans.py,src/shared/python/swing_comparison/__init__.py,tests/unit/swing_comparison/test_threshold_spans.py,docs/motion_capture/trace_review.md"
---

Branch feat/upstreamdrift-17745-live. TDD: the test module came first, failed on the missing
module, then caught a real defect where `float()` coerced a text cell such as "2.0" into a
reading, so validation accepts `numbers.Real` only. The kernel walks each side of the mark
over the recording's own timestamps, folds NaN into a missing sample, and records a flank only
where a below-threshold sample was observed, so an unresolved crossing stays a lower bound and
a lone mark reports no duration. Validated: the swing_comparison unit suite (101 passed),
ruff, mypy, code-quality, title-case, suite-marker ratchet and the architecture budget.
Residual: the panel toggle and band rendering stay on #17745, referenced not closed.
