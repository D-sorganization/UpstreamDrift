### Body-Part Visualisation Toolkit

`src/shared/python/body_part_viz/`

- `body_part_viz` package with shapes / fitters / renderers / asset
  library — the **canonical shape stack** for any tool that draws body
  segments. See [ADR 0008](../../adr/0008-body-part-viz-toolkit.md).
- `BodyPartShape`, `ShapeFitter`, `ShapeRenderer` — runtime-checkable
  Protocols. Implementations live under `shapes/`, `fitters/`,
  `renderers/`.
- `MatplotlibRenderer` — **canonical 3D renderer for any new tool that
  needs marker / mesh rendering.** A `PyQtGLRenderer` ships alongside
  for tools that need GPU-rate redraws; both implement the same
  `ShapeRenderer` Protocol.
- `default_body_segments` (in `motion_matching/`) — canonical full-body
  segment label set; pair with this toolkit to drive segment lists in
  the C3D Viewer, the matcher, and the URDF generator.
- `SegmentVizSet` / `SegmentVizSpec` — JSON v2 persistence with
  auto-migration from the legacy v1 `SegmentSet`.
- `ShapeLibrary` — bundled mesh resolver under
  `assets/body_part_shapes/default/`; named shapes (head, torso,
  upper_arm, …) are available from a fresh install.
- `urdf_bridge.shape_to_urdf_visual` — re-use the same shape vocabulary
  as URDF visual elements; a custom mesh imported in the C3D Viewer is
  re-usable as a URDF visual link without re-modelling.
- `renderers.projective_renderer`: `SurfaceMesh`, `SurfaceLayer`, `render_surface_layer` and `composite_surface` project shared shape triangles
  through an explicitly supplied saved camera, with near-plane clipping,
  perspective-correct nearest depth and checked opacity. Use this for
  source-footage registration rather than a free-view camera screenshot.
- `ShapeOverlayOptions` validates finite opacity in [0,1]; `shapes.BoxShape`
  joins the existing capsule/ellipsoid primitives. `visual_skeleton` remains
  the shared native-definition visual provider. Derived surfaces are model
  proxies where authored visual solids are absent, not measured anatomy.
- `inertia_geometry.inertia_ellipsoid` is the one tensor-to-ellipsoid
  conversion. `inertia_export.build_inertia_view` turns spec bytes and physics
  poses into a hashed solid table and poses; `mujoco/python/inertia_view_export.py`
  runs it on a fit bundle and `scripts/showcase_inertia_view.py` renders it with
  `--inertia-view off|solid|ghost` (default `off`). The shapes match mass, centre
  of mass and inertia; they are not anatomy, and size shows inertia per unit
  mass. Impossible tensors are flagged, never repaired. See the
  [Inertia View Mass Ledger](../../development/full_body_models/INERTIA_MASS_LEDGER.md)
  for per-body sources and the subject mass comparison.
- `inertia_parity.check_inertia_parity` is the one comparison of the drawn
  ellipsoids with what an engine integrates: mass, COM, tensor and the
  [generalized mass matrix](../../development/full_body_models/INERTIA_MATRIX_PARITY.md),
  with armature listed apart and included once. An engine joins by implementing
  `InertiaEngine`; do not copy the comparison. The only adapter so far is
  `mujoco/python/inertia_view_parity.py` (per weld group, `mjModel` readings).
  Reproduce from public specs and synthetic poses with
  `python -m scripts.check_inertia_view_parity` (set `PYTHONPATH` to `.` and
  `vendor/ud-tools/src`).
- See `docs/user_guide/body_part_viz/` for end-user workflow guides
  and `docs/api/body_part_viz.md` for the full API surface.
