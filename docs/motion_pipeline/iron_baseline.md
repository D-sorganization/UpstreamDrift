# 7-Iron Baseline and Speed Ladder

WP-17 of #17860 uses `swing_comparison.iron_baseline`. Call
`load_iron_baseline(shaft_model_id=...)` with an iron-specific flexible shaft
calibration ID. The standard capture resolver selects `data/C3D_TA_Iron.c3d`
or the configured data directory. The canonical loader verifies the file
digest, marker labels, units and clock. No capture is read at module import.
A missing or substituted capture raises before any solve.

`IronBaseline` associates the native iron events, measurement map and
provenance with the `IRON_7` mass, geometry and inertia catalogue entry.
Keep the native frame and clock for fitting. Its marker positions are in
metres. The capture digest and shaft ID identify the unretimed reference.
A solver supplies calibrated shaft properties and binds its inputs and
pipeline revision into the library provenance hash.

Pass `run_iron_ladder(baseline, solve)` a callable taking that baseline and
one `SwingFamilySpec`. Fit and replay native timing first. Solve each other
rung independently from the same reference. Report measured pre-contact
speed within 0.1 mph of each request, or an explicit failure. The returned
order is 75, 85, base, 100 and 110 mph. Base speed is measured, never
interpolated. An unavailable solve remains unrun.

Run `python3 -m pytest tests/unit/swing_comparison/test_iron_baseline.py`.
Synthetic marker arrays and a fake solver check routing and rejection paths.
They provide no measured iron speed, fitted trajectory or physical admission.
