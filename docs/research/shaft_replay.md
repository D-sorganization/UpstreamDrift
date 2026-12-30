# Shaft Replay Sweeps

## Inputs and Reproduction

Run `python -m pytest -q tests/unit/club_fitting/test_replay_sweep.py`.
The synthetic integration case serializes one prescribed grip track (seconds,
world metres and club-to-world rotation matrices) and reuses the existing
[grip-driven solver](grip_driven_shaft_start_state/grip_driven_shaft_start_state.md)
with dimensionless stiffness scales 0.8 and 1.0. Require identical cold runs
and distinct peak deflections. This test exercises shaft motion only.
WP4 contact and flight require a solver that consumes the supplied strike.

## Design and Cache

Axis names sort lexically. Grid levels retain input order. SciPy's seeded
Latin hypercube samples each marginal stratum once, scaling unit coordinates
by lower bound plus coordinate times interval width. Pin SciPy for reproduction.
Use one ReplaySweep per deterministic solver and fixed configuration. Supply
all varying inputs through numeric parameters, motion bytes and signed face
offsets (metres toward toe and crown). SHA-256 covers canonical JSON of these
inputs (motion by digest) and limits. The in-memory cache lasts for that
instance. A changed solver or calibration requires a new instance.

## Record Interpretation

The legacy input is a flat FlexRow.record() from flex_sweep.json, optionally
marked schema_version 1. Migration preserves all row fields in metrics and
leaves unrecorded strike and feasibility unknown. The v2 reader also accepts
adaptive records. Replay never estimates golfer adaptation.

For each available demand and engineering limit, feasibility means peak
absolute torque (N·m) or angular excursion (degrees) is at most its limit.
Missing either gives null. The v2 reader recomputes both flags and rejects a
row whose recorded flags disagree. These caller-supplied screens have no clinical
calibration. They establish neither player safety nor physical acceptance.
