---
issue: 16017
summary: "Add ISP WP-2 MacKenzie net-force decomposition, gap-aware plane-motion metrics, and guarded swing-plane classification (#16015)."
---

Implements `src/shared/python/biomechanics/isp_force_metrics.py` (`IspForceDecomposition`, `IspPlaneMotionMetrics`, `decompose_mackenzie_force`, `compute_isp_plane_motion`) and guards `classify_swing_plane` in `src/shared/python/biomechanics/shallowing/passive_squaring.py` against non-finite or invalid metrics. Covered by `tests/unit/biomechanics/test_isp_force_metrics_16017.py`.
