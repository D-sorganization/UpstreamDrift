---
issue: 17412
summary: "Add zero-PII inspect_rw3 CLI and fail-closed RW3Adapter stub (PR 2 of #17412)"
next_step: "Add CIR RigidBody6DOFTrajectory + ConversionProvenanceReport (PR 3), then C3D sink + convert_mocap (PR 4); keep full RW3 parser (PR 5) blocked on real samples."
branch: "feat/17412-rw3-inspector-and-stub"
paths: "src/shared/python/motion_pipeline/inspect_rw3.py,src/shared/python/motion_pipeline/sources/rw3_adapter.py,src/shared/python/motion_pipeline/sources/__init__.py,tests/unit/motion_pipeline/test_rw3_inspector_and_stub_17412.py"
---

Adds a read-only zero-PII forensic inspector (`inspect_rw3`) with `--emit-synthetic-fixture` for hosted CI and registers a fail-closed `RW3Adapter` stub raising `UnverifiedRW3SchemaError`.
