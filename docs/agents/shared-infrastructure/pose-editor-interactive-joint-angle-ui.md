### Pose Editor (Interactive Joint-Angle UI)

`src/shared/python/pose_editor/`

- `core.{JointType, JointInfo, PoseEditorState}` — joint metadata
  dataclasses; engine-agnostic.
- `widgets` — slider/spinbox composites for editing joints.
- `library` — preset poses.
- Used by per-engine GUIs (MuJoCo, Drake) for live joint editing.
  **Not** the same as the _starting-pose matcher_ (which solves a
  rigid-body transform across an entire skeleton, not per-joint).
