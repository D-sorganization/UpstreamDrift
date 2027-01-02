### Mocap Data Loading

`src/shared/python/club_data/`

- `catalog.py` — optional attributed club properties/build identity; `catalog_io.py`
  provides validated exchange and `catalog_legacy.py` marks historical defaults unverified.
  See [club specification guide](../../motion_capture/club_catalog.md).
- `targets.py` — engine-agnostic loaders for C3D, CSV, JSON, xlsx mocap.
- **Wiffle xlsx values are in CENTIMETRES** despite the workbook's
  "Definitions" tab claiming inches. The MATLAB loader
  (`load_club_target_excel.m` line 53: `CM_TO_METRES = 0.01`) is the
  source of truth — see `MATLAB_GOLF_MODEL_GUIDE.md`.
- `src/shared/python/motion_pipeline/scaling/body_models.py` —
  `build_body_model(markers, schema)` infers an articulated `SkeletonRig` from
  named markers (COCO-17, BODY_25, MediaPipe-33, Plug-in-Gait). The pelvis
  centre stays at its frame-0 position because rig joints are revolute only.
- `src/shared/python/motion_capture/joint_center_capture.py` - reads a markerless
  C3D export of estimated joint centres (points, cameras, events, channels and
  source notes). Check `has_known_time_base` before reporting any speed.
