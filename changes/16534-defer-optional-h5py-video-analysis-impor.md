---
issue: 16534
summary: "Defer optional h5py/video/analysis imports so engine loaders import without the HDF5 stack, and only advise installing MuJoCo when mujoco itself is missing"
dl_state: "in_review"
next_step: "Review and merge the fix PR"
branch: "fix/16534-defer-optional-imports"
paths: "src/engines/loaders.py,src/shared/python/engine_core/base_physics_engine.py,src/shared/python/analysis/affine_drift_coupling.py,src/shared/python/motion_pipeline/sources/deeplabcut_adapter.py,src/shared/python/motion_matching/diagnostics/__init__.py,src/shared/python/motion_matching/loaders/_align.py,tests/unit/test_deferred_optional_imports.py"
---

Blocked optional imports behind their real use sites; new test blocks h5py in a subprocess with MuJoCo installed.
