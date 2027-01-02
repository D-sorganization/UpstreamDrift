## Native OpenSim Marker Geometry

`tour_matching/native_marker_geometry.py` supplies explicit native body-attached
frame poses and station positions for `OpensimMatchingPlant` and existing shared
calibration/trajectory IK. It validates actual native assembly and all source
coordinate ranges; it does not supply dynamics or grip closure. Reuse the existing
`full_body_ik.solve_full_body_ik_trajectory` optional finite `coordinate_bounds`
for bounded TRF. See canonical chapter26 and #11903; do not reintroduce metadata
placeholders or revive the retired OpenSim IK backend.
