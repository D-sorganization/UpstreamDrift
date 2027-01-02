## Unified Mocap Coordinate Frames

Use `src.shared.python.motion_pipeline.coordinate_frame` (#17949) for
right-handed `CoordinateFrameSpec` resolution, anatomical `up_axis` /
`target_axis` inference overriding missing or contradictory `POINT:Y_SCREEN`,
verified SO(3) conversion to canonical `+Z` up and Three.js `+Y` up, truthful
C3D `X_SCREEN`/`Y_SCREEN`/`UNITS` export metadata, and SwingLab
`ViewerFrameState` gating.
