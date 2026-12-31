# Motion Matching Documentation

Entry point for documentation covering UpstreamDrift's motion-matching
pipeline: target loading, cost terms, validation, and the desktop
preview tool.

## Contents

### Architecture decisions

- [ADR 0006 — Multi-Source Motion Targets](../adr/0006-multi-source-motion-targets.md)
  Decision record for the `ClubTarget` / `ClubBallTarget` / `BodyTarget`
  - `MultiSourceTarget` aggregator surface and the format-agnostic
    loader dispatchers.
- [ADR 0008 — Body-Part Visualisation Toolkit](../adr/0008-body-part-viz-toolkit.md)
  Decision record for the shared `body_part_viz` package that backs
  the C3D Viewer's Segments tab, the starting-pose matcher, and the
  URDF generator with one shape / fitter / renderer stack.

### Specifications

- [Matched Swing Program Tracker](../development/matched_swing_program/README.md)
  Single source of truth for the six-engine matched swing program (epic #10363),
  physical acceptance gates (G1/G2/G3), run ledger, and wave plan.
- [CLUB_IK_SPEC](../../src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/CLUB_IK_SPEC.md)
  Inverse-kinematics specification for the club chain shared between
  the MATLAB and Python loaders.

### Tools

- [Starting-Pose Matcher README](../../src/tools/starting_pose_matcher/README.md)
  PyQt6 desktop tool for previewing motion targets and aligning
  starting poses before optimisation.

### User guides

- [Loading Motion Targets](../user_guide/motion_matching/loading_targets.md)
  How to load club, ball-aware, and full-body targets from xlsx,
  `.mat`, and `.c3d` sources, including a worked example.
- [Body-Part Viz — Quickstart](../user_guide/body_part_viz/quickstart.md)
  Load a C3D, open the Segments tab, swap a line for a library shape,
  save.
- [Body-Part Viz — Custom Mesh Import](../user_guide/body_part_viz/mesh_import.md)
  Bring in a custom STL / OBJ / PLY / GLB; sizing, rest-pose fitting,
  performance considerations.
- [Body-Part Viz — Asset Author Guide](../user_guide/body_part_viz/asset_author_guide.md)
  Add a new shape to the bundled default library; manifest schema and
  procedural-generation script.

### Force Redistribution

- [Convergence Result Contract](../design/force_redistribution_convergence.md)
  Distinguishes candidate feasibility from optimizer convergence.

### API reference

- [`body_part_viz`](../api/body_part_viz.md) — public API surface for
  the shared shape / fitter / renderer toolkit.

### Related guides

- [Surrogate Training Guide](SURROGATE_TRAINING_GUIDE.md)
  Training the surrogate model that the matcher consumes.

## Identifiability With Sparse Markers

`probe_spec_identifiability` estimates the Jacobian `J` of world marker
positions in metres with respect to joint angles in radians and translations
in metres. The central difference step is `1e-6 * max(1, abs(q_i))` in the
coordinate's own units. This is a local kinematic diagnostic. A positive
prior weight adds `sqrt(weight) * I` as extra rows, so the resulting rank
includes information supplied by the prior.

For n coordinates and m observations with m < n, a reduced SVD discards
n − m null directions and can label unmeasured coordinates reliable.
The probe retains all n right singular vectors and assigns zero singular
values to the missing directions. With the default rank cutoff of 1e-6
times the largest singular value, the null basis must have n − rank columns.
The synthetic checks verify that J annihilates those columns and that
the decomposition reproduces `JᵀJ` even with no observations.

Run `python -m pytest tests/unit/motion_matching/test_marker_nullspace.py`.
