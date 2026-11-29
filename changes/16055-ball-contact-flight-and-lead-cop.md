---
issue: 16055
summary: "Resolve downswing ball contact and ball flight for provenance-free bundles such as driver_v2_bundle.npz, and document the bundle's unilateral trail-foot contact limitation around impact."
---

Fixes ball placement (`ball.py`) and flight launch (`flight_tracer.py`) when a bundle lacks `provenance['impact_time_s']` or its downswing face centre passes higher than the 4-inch tee clamp would reach without pushing the ball off the clubface (`MAX_FACE_OFFSET_M`). Also adds regression tests in `tests/unit/tools/native_viewer_export/test_ball_contact_and_cop_16055.py` verifying clubhead-ball contact (`miss <= ball_radius_m`), ball flight launch, and the physical GRF/CoP behavior on `driver_v2_bundle.npz` (where the bundle's own `reference_q` lifts `calcn_l` at `t=1.325..1.350s` before landing post-impact at `t=1.400s`).
