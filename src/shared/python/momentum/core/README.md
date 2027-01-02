# Momentum Visuals v1

Use dataclasses.asdict on synthetic_fixture() or physics.compute(...). Only synthetic data may leave the machine.
Supply uniform seconds, unique names, kg, world COM positions (m), local-to-world rotation matrices and world COM inertias (kg m²).
Arrays use time then body then Cartesian axes. Preset A assigns lumbar to hips and shoulder girdle to torso.
Preset B joins legs and hips below the thorax. Custom partitions must cover each body once.

With D the centered degree-five Savitzky–Golay derivative, v = Dr and ω is the axial vector of skew((DR)Rᵀ).
The odd window approximates 1.92 times sample rate divided by 30 Hz (relative derivative −3 dB), minimum seven.
Edges use polynomial interpolation. Short windows and low sample rates can miss this bandwidth. Impact rates are smoothed.
P = Σmv and H(O) = Σ[Iω + (r − O) × mv] in kg m/s and kg m²/s. D acts separately on vectors and magnitudes.
Each mode uses its maximum including whole. Below 3% hold the previous axis (initial fallback +Z). Trend deadband is 0.2 peak/s.

For a free distal set with only gravity and the interface, F = DP − Mg and M(Q) = DH(COM) + (COM − Q) × F.
Supply combined cuts with determinable false for closed loops. Never split the wrench. Exclude other contacts via trusted bounds.
External moment residual is DH(system COM) minus supplied external torque there, in N m. It is diagnostic only.
All differentiated poses are estimated. Independent hand angles are unavailable from shared grip rotation.

Run python -m pytest tests/shared/python/momentum/core for synthetic verification.
Absolute limits are 1e-9 for partition, transfer and open-chain balance and 1e-6 for analytic spin.
These checks do not validate capture calibration, contact forces or post-impact dynamics.

## Two-Swing Comparison

`compare.compare(subject, reference)` aligns two swings by address, top, transition, delivery, impact and finish
(linear in time between events) and returns subject-minus-reference traces; `to_wire` gives strict JSON.
Both payloads must share one world frame and one group partition (same names, same bodies per name). The original v1 payloads are embedded unchanged as `subject` and
`reference`; `subject_frame` and `reference_frame` give the synchronized frame for each phase sample.
Normalisation: angular momentum by Mh², linear momentum by Mh, force by Mg, moment by Mgh.
Uncertainty is a sensitivity estimate only: event timing shift combined with supplied interface error floors.
It excludes marker, inertia and club model error. `score` is RMS difference over RMS uncertainty, address to impact.
`thoracic` is the lower body acting on the upper body. `python -m src.shared.python.momentum.core.dynamics --help`
rebuilds both presets from two dynamics archives.
Comparison validates both source clocks and every consumed vector before interpolation: frame times must be
finite and strictly increasing, and vector components must be finite real numbers (booleans are rejected).
Every other number in the embedded payloads must be finite too, consumed or not. NumPy numbers and arrays are
accepted; `to_wire` writes them as native JSON numbers and lists without changing the caller's payload.
Accepted ranges, otherwise `ValueError`: nonzero vector components and floors between 1e-100 and 1e100 in
magnitude, frame times up to 1e100 s in magnitude and at least 1e-9 s apart, body mass and height between 1e-30
and 1e30. Integer body sizes are kept exactly; other reals must be exact as a float. A score too large for a
float is an error, never a non-finite or null result.
A legitimately missing interface sample is not an error; it stays null. For a comparison trace,
`determinable` therefore means the load is present in every frame of both swings and every present load is
determinable. That differs from v1 `Interface.determinable`, which only says whether a present combined
closed-loop wrench may be split: a trace can be not determinable purely because a load is absent somewhere,
while every load that is present could be split.
