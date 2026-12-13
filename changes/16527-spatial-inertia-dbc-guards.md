---
issue: 16527
summary: "Guard shared spatial inertia construction against non-finite mass, COM and inertia entries and reject an inertia tensor with a negative principal moment"
dl_state: "in_review"
next_step: "Independent exact-head review, then merge queue (not self-armed)"
branch: "fix/16527-dbc-physics-guards"
paths: "src/shared/python/spatial_algebra/inertia.py,tests/unit/dbc/test_dbc_spatial_inertia_16527.py"
---
