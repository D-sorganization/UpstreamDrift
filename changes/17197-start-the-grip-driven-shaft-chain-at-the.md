---
issue: 17197
summary: "start the grip-driven shaft chain at the static bend's own rate; floor the outlier residual"
---

# Grip-Driven Shaft Run No Longer Starts at Rest Inside a Moving Bend

`_ChainSim.run` started the shaft chain at the quasi-static bend with zero
chain velocity, although the prescribed hand motion moves that bend. The
velocity error excited a free vibration of the chain (period about 0.16 s), so
the phase at impact, and with it the club-speed change a flex sweep reports,
depended on `lead_in_s`, a numerical setting. Measured on the reference arc the
stiffness 1.0 to 0.8 club-speed change read -0.127 to +0.025 m/s over lead-in
times 0.20-0.45 s, with a sign change.

`_ChainSim.run` now starts at `_ChainSim.static_bend_rate(t0)`, the central
difference of `quasi_static` at the start instant (half-step 1 ms). A residual
lead-in dependence of about 0.03 m/s and one sign remains, because the static
bend also accelerates; that allowance is stated in the `flex_sweep` module
docstring and published as the `start_state_lead_in_sensitivity` disclosure,
which the F5 gate now requires alongside the other modeling limits.

`grip_motion.repair_outliers` also flagged samples on a smooth synthetic arc: it
compared each residual against `k` times the median residual, and on clean data
that median is the signal's own float noise. Residuals must now also exceed a
1e-6 floor, so a smooth track reports no repaired samples while a planted
0.5 m excursion is still repaired.

Tests: `tests/unit/club_fitting/test_grip_driven_shaft.py` pins that the fixture's
static bend is moving, that the run starts at its rate, and that the start state
keeps the chain on the quasi-static bend; `test_grip_motion.py` pins the smooth
arc reporting nothing; the disclosure and gate tests follow the new requirement.

The calculation-level reference for the start state, the 1 ms step, the outlier
floor and the remaining allowance is
`docs/research/grip_driven_shaft_start_state/grip_driven_shaft_start_state.md`.
It records the fixture provenance, the reproduction commands and the failed
experiments, and it states that the 0.20-0.45 s sweep table stays on `#17197`:
the reference arc it is measured on is not on `main`, so this change carries a
`Refs #17197`, not a close.
