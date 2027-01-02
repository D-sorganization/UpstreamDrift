## Optical Club Studies

Use `src/shared/python/motion_matching/cluster_observations.py` to validate the
clock and marker triangles and fit both clusters to their first shared
observation with the existing pose solver. Each cluster keeps its own missing
observations.

Related studies in the same package are tracked separately. The relative
motion study (#17655, `cluster_motion.py`) measures offsets in the moving
grip frame and reports both fit errors. The component study (#17660,
`club_rotation.py`) projects centered angular velocities onto the line
between the two centroids. Its offline report uses `club_rotation_report.py`
and `club_rotation_view.html` for pinning, CSV and print.
