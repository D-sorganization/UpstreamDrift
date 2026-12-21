---
issue: 16984
summary: "Marker residual gate (Refs #16984) fails closed: an undeclared segment set is refused unless the caller names infer_expected_segments=True, the new expected_marker_counts_m pins markers per segment (MISSING_MARKERS/EXTRA_MARKERS), and all-zero or coincident segment residual sets now yield DEGENERATE_MARKERS instead of scoring a perfect fit. Explicit raises and verdict tokens only, so python -O refuses identically."
title: "Marker Residual Gate Fails Closed on Undeclared Coverage and Degenerate Markers"
branch: "fix/ud-16984-marker-gate-fail-closed"
paths: "src/shared/python/motion_matching/opensim_inertia_gate.py,tests/unit/motion_matching/test_opensim_inertia_gate_16984.py,tests/unit/motion_matching/test_opensim_inertia_gate_13991.py"
---

Grounded on origin/main 0b8ae62ff: all three findings reproduce. Verified locally with a temp venv (pytest+numpy): 136 passed across test_opensim_inertia_gate_13991.py, test_opensim_inertia_gate_16984.py and test_opensim_inertia_gate_audit_followups.py, plus PYTHONOPTIMIZE=1 and a subprocess -O parity probe with matching digests. ruff check/format and scoped mypy clean on the touched source. No production caller exists for the gate, so the tightened default breaks no shipped path.
