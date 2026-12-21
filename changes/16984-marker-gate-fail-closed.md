---
issue: 16984
summary: "Marker residual gate (Refs #16984) fails closed: an undeclared segment set is refused unless the caller names infer_expected_segments=True, the new expected_marker_counts_m pins markers per segment (MISSING_MARKERS/EXTRA_MARKERS), and all-zero or coincident segment residual sets now yield DEGENERATE_MARKERS instead of scoring a perfect fit. Explicit raises and verdict tokens only, so python -O refuses identically."
title: "Marker Residual Gate Fails Closed on Undeclared Coverage and Degenerate Markers"
branch: "fix/ud-16984-marker-gate-fail-closed"
paths: "src/shared/python/motion_matching/opensim_inertia_gate.py,tests/unit/motion_matching/test_opensim_inertia_gate_16984.py,tests/unit/motion_matching/test_opensim_inertia_gate_13991.py,docs/development/monolith_refactor_register.md"
---

Grounded on origin/main 0b8ae62ff: all three findings reproduce. Verified locally with a temp venv (pytest+numpy): 136 passed across test_opensim_inertia_gate_13991.py, test_opensim_inertia_gate_16984.py and test_opensim_inertia_gate_audit_followups.py, plus PYTHONOPTIMIZE=1 and a subprocess -O parity probe with matching digests. ruff check/format and scoped mypy clean on the touched source. No production caller exists for the gate, so the tightened default breaks no shipped path.

check_architecture_budget.py refused the first cut with evaluate_marker_residual_gate at 143 > 100 function-lines. The gate is now split into _declared_cover (cover validation and the named opt-out), _segment_stats/_event_stats (per-segment and per-event reduction) and _segment_failures/_event_failures/_coverage_failures (token emission). The split is behaviour-preserving by construction: every validation still runs in its original position, no cap or tolerance moved, and the failed_gates token order (segment RMS, peak, degeneracy, marker counts, event RMS, missing events, segment cover, overall) is unchanged, so the -O parity digests still match.

The added fail-closed surface takes opensim_inertia_gate.py across the 800 LOC register threshold (831 on this branch, 840 at the merge with #17023), so its row is recorded in docs/development/monolith_refactor_register.md, as the register's ratchet requires for any file crossing that size. The rest of the table keeps its existing LOC values rather than being re-derived from this branch, which lags origin/main by three commits: the gate compares file sets, so a full regeneration here would only add unrelated drift, while the one recorded row makes the set match.
