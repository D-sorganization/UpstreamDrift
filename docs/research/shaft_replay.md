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

## Comparing Fits Under Uncertainty

WP6 (#18005) compares eligible v2 records by design ID. Supply one motion,
strike, delivery model and calibration per comparison. Screen torque and ROM
before calling. Unknown feasibility remains unknown. Callers must verify motion
provenance because the input hash covers both motion and design.

```python
from src.shared.python.club_fitting.fit_pareto import Objective, pareto_front

result = pareto_front(
    screening_rows,
    {"speed_mps": Objective("max", "speed_error_mps"), "spread_m": Objective("min")},
    n12=refined_rows,
)
```

The two mappings contain the same IDs and design parameters. Supply the
link count through the solver configuration. Omit the N=12 mapping for a
screening result only. A named error metric supplies a nonnegative half-width
in the objective's units. Without one the score is a point. No error model
or confidence level is inferred.

Compare every pair at each supplied resolution. Negate minimized scores so
larger is better. A design dominates if it is at least as good on every axis
and better on at least one at each resolution. Apply these exceptions first.

1. A strict reversal on any axis in the WP3 convergence gate gives
   `n12_rank_flip`. The comparison uses the gate's flipped pairs only.
   Refinement alone does not certify convergence.
2. Intersecting closed intervals [score − error, score + error] on any axis
   with at least one positive half-width give `uncertainty_overlap`.
3. Equal point vectors at either resolution give `identical_score`.

The frontier lists all undominated IDs in lexical order. A trade-off keeps
both candidates in their pair without declaring a tie. Ties describe individual
pairs, even below the frontier. Overlap is nontransitive, so a third design
can eliminate one member of a tied pair. A point-only comparison discarded
a tied candidate in the synthetic boundary test. Reproduce with
`python -m pytest tests/unit/club_fitting/test_fit_pareto.py`.
