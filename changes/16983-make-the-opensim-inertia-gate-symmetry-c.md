---
issue: 16983
summary: "Make the opensim inertia gate symmetry check relative to the tensor magnitude with a scale floor, so a tiny tensor cannot pass while asymmetric by 2e5 times its own scale"
next_step: "Merge this slice; #16976 audit finding F2 closed"
title: "Relative Symmetry Tolerance in the OpenSim Inertia Gate"
owner: "e2e-UpstreamDrift-16983"
branch: "fix/16983-opensim-sym-relative-tolerance"
paths: "src/shared/python/motion_matching/opensim_inertia_gate.py,tests/unit/motion_matching/test_opensim_inertia_gate_13991.py"
---
