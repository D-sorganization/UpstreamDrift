---
issue: 17412
summary: "Add CIR RigidBody6DOFTrajectory with SO(3) and virtual triad projections (PR 3 of #17412)"
next_step: "Add ConversionProvenanceReport, MocapSinkAdapter registry, dual-encoded C3D writer, and convert_mocap CLI/API (PR 4)."
branch: "feat/17412-cir-6dof-and-provenance"
paths: "src/shared/python/motion_pipeline/sixdof.py,src/shared/python/motion_pipeline/contracts.py,src/shared/python/motion_pipeline/sources/base.py,tests/unit/motion_pipeline/test_sixdof_cir_17412.py,tests/unit/motion_pipeline/test_strict_physical_model.py"
---

Adds `RigidBody6DOFTrajectory` (SE(3), hemisphere continuity, SI m/rad, right-handed Z-up, unwrapped SO(3) `omega = 2 * q_dot * q*`, 100 mm virtual marker triad round-trip, fail-closed calibration gate), reusing `pose_interchange.se3` rotation helpers.
