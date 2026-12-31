# Flexible-Head Delivery Convergence

WP-16b of #17860 consumes a projected path through `converge_delivery` in
`src/shared/python/swing_comparison/delivery.py`. Set `DeliverySettings.spec`
to a WP-11 request with a speed target. The diagnostic adapter maps the library
key `7iron` to the WP-20 key `iron7`. Bind the WP-16a path, club,
shaft calibration and initial conditions in the replay callback. Apply the
absolute trim by closed-chain IK and integrate the coupled flexible shaft at
each tempo and step. A missed geometric impact or failed projection must raise.

Use measured pre-contact head speed in mph. In the impact frame, return signed
delivered minus target strike coordinates in mm and the shortest signed face
error in degrees. Positive trim moves delivery along the corresponding positive
axis. Supply club-calibrated strike and face tolerances and total correction
bounds. No universal geometry calibration is assumed.

At each pose, Brent’s method brackets the requested speed (at most 135 mph)
over positive uniform tempo factors. Pass WP-20 `timestep_halving` to check
the coupled outcomes at h and h/2. Both speeds must be within 0.1 mph of
target. From the refined errors e, update trim u by projecting u − d e onto
the displacement disk and angle interval. The relaxation d defaults to 0.5
and never changes shaft damping. Accept only simultaneous convergence.
Saturation, an invalid solve or 16 unsuccessful iterations by default raise
`DeliveryFailure`. Record `solver_failed` without a solution.

Use `converge_at_tempo` with `GeometrySettings` for native timing or a prescribed
tempo. It closes strike and face with the same checks and refuses a speed target.

Run `python3 -m pytest tests/unit/swing_comparison/test_delivery.py`.
The synthetic fixture exercises cross-coupling and saturation. Live delivery
and realizability require the merged operators, diagnostics and admission gate.
