### Cross-Engine Pose Interchange

`src/shared/python/pose_interchange/`

- `CanonicalPose` — frozen dataclass; pelvis SE(3) + joint angles in
  the canonical convention (intrinsic XYZ Euler in degrees, joint names
  matching `reference_golfer_setup`). See ADR 0012. **For full dynamic
  state (q, v, a + quaternion floating base), see the `canonical-v2`
  contract — [ADR-0026](../../adr/0026-canonical-dynamic-state-v2.md) /
  [`docs/conventions/canonical-v2.md`](../../conventions/canonical-v2.md)
  (Canonical Core EPIC #6772).**
- `PoseConventionAdapter` — runtime-checkable Protocol; one
  implementation per engine in `adapters/`.
- `LiveKinematicsService` — Protocol; one implementation per engine in
  `services/`. Falls back to `MockKinematicsService` when the engine
  wheel is absent.
- `pose_io` — save/load to engine-native initial-state files and to
  `BodyTarget` motion-matching JSON.
- User guides:
  [`docs/user_guide/pose_studio/quickstart.md`](../../user_guide/pose_studio/quickstart.md),
  [`docs/user_guide/pose_studio/cross_engine_conventions.md`](../../user_guide/pose_studio/cross_engine_conventions.md),
  [`docs/user_guide/pose_studio/save_formats.md`](../../user_guide/pose_studio/save_formats.md).
