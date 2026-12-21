---
issue: 16982
summary: "Accept exact axisymmetric-planar and flat-plate (SPD planar lamina) inertia tensors by rejecting only triangle-inequality deficits beyond the numerical tolerance in the opensim inertia gate"
dl_state: "in_review"
next_step: "Merge this slice; symmetry tolerance remains with #16983"
title: "Accept Exact Triangle Equality for SPD Planar Laminae Within Tolerance"
owner: "ud-16982-triangle-equality"
branch: "feat/ud-16982-triangle-equality"
paths: "src/shared/python/motion_matching/opensim_inertia_gate.py,tests/unit/motion_matching/test_opensim_inertia_gate_13991.py"
---
