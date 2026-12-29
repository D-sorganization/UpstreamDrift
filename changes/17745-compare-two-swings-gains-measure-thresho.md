---
issue: 17745
summary: "Compare Two Swings gains measure_threshold_spans, which reports how long consecutive recorded samples stayed at or above each fraction of a marked sample's own reading on both sides, separating observed spans from unresolved crossings and a lone sample from a measured duration (#17745)."
dl_state: "in_review"
next_step: "Re-review exact head; note that #17745 was closed as completed by #17746 (browser Event Bands panel). This PR ships only the standalone Python counterpart aligned with bands/model.ts."
branch: "feat/upstreamdrift-17745-live"
paths: "src/shared/python/swing_comparison/threshold_spans.py,src/shared/python/swing_comparison/__init__.py,tests/unit/swing_comparison/test_threshold_spans.py,docs/motion_capture/trace_review.md"
---

Branch feat/upstreamdrift-17745-live. TDD: the test module came first, failed on the missing
module, then caught a real defect where `float()` coerced a text cell such as "2.0" into a
reading, so validation accepts `numbers.Real` only. Follow-up review against merged #17746
(`ui/src/components/analysis/traceReview/bands/model.ts`) aligned `STANDARD_FRACTIONS`
`(0.50, 0.75, 0.90, 0.95)`, `MAX_SAMPLE_INTERVAL_S = 0.01`, and the inclusive boundary
tolerances (`1e-12 s` for subtracted timestamps, `2 * sys.float_info.epsilon * level` for
threshold products), plus `level > 0.0` underflow and `event_index` int validation. The
kernel walks each side of the mark over the recording's own timestamps, folds NaN into a
missing sample, and records a flank only where a below-threshold sample was observed, so an
unresolved crossing stays a lower bound and a lone mark reports no duration. Note: #17745
closed as completed with #17746 (which delivered the browser **Event Bands** panel); this
module is a standalone Python counterpart with no current in-repo caller.
