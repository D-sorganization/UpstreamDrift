---
issue: 16082
summary: "Add independent club momentum-balance, projector, least-cancellation, and KKT ZTCF/ZVCF load audit module."
---

Added `src/shared/python/biomechanics/load_audit.py` and unit tests in `tests/unit/shared/biomechanics/test_load_audit_16082.py` for Epic `#16082` (Expert Panel `th_f5086f9eb4f5`). Implements independent club net wrench reconstruction at the grip hub, mathematical separation of velocity null-space `N` and grasp-map kernel `K_G` projectors, least-cancellation bilateral hand-load audit reusing `hand_load_nullspace.solver`, and independent KKT constrained-solve ZTCF/ZVCF superposition validation.
