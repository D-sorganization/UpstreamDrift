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

## Ordered Flex Designs

```python
from src.shared.python.club_fitting.replay_sweep import FlexSweepSpec

preset = FlexSweepSpec(flexes="4-flex")
custom = FlexSweepSpec(
    flexes=["Senior", 241.5, ("Sample", 253)],
    address_convention="soled",
    adjustment_mode="synthetic_override",
)
# For an existing ReplaySweep engine, both forms run the same design.
rows = engine.run(preset, motion, strike)
assert rows == engine.run(preset.expand(), motion, strike)
```

The [rating table](../../src/config/shaft_flex_frequencies.json) supplies X-Stiff
272, Stiff 258, Regular 244 and Senior 230 cycles per minute (CPM), in that
order. A custom list preserves order and repetitions. Each item is a rating
name, a positive finite CPM or a label and CPM pair. A numeric item gets a
label such as `241.5 CPM`.

The evaluator receives a numeric `flex_cpm` point. Bind it to the intended
fixed setup. The tags describe the design and do not apply geometry or convert
CPM to stiffness. Address is `square_face` (default) or `soled`. Adjustment is
`sleeve` (SleeveSetting, default) or `synthetic_override` (SyntheticOverride).
Both are independent of `delivery_model`. Adaptive designs expand, but replay
accepts only `replay` (default).

Each case contributes its tags to the cache key. The existing v2 `metrics` map
carries `flex`, `flex_cpm`, `address_convention` and `adjustment_mode`. Delivery
stays at the top level. Conflicting solver tags fail before caching. Plain
points and historical rows acquire no inferred tags.

Run `python3 -m pytest tests/unit/club_fitting/test_flex_sweep_spec.py`.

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

## Ranking Paired Shaft Sweeps

Use `club_fitting.pareto.rank_fits(n4, n12, goals, half_widths)` on two
maps from design ID to v2 sweep record. Set the link count in the solver,
keeping the design parameters and replay inputs identical between sweeps.
Use one motion, delivery model, strike and set of limits. The function
checks paired parameters and input hashes. The caller must verify common
motion across designs and the solver resolutions because the records do
not expose either separately. Use synthetic IDs for synthetic designs.

Declare each objective as `min` or `max`. Supply a nonnegative N=12
half-width for each design and objective in the metric's own units, even
for an exact value (zero). No uncertainty is inferred or calibrated here.
For minimization, negate the center before comparison. Compare closed
intervals from center minus half-width to center plus half-width.

- Equal point values contribute no advantage. Otherwise any intersection,
  including touching endpoints, withholds dominance for that pair.
- A strict order reversal in any objective between N=4 and N=12 takes
  precedence over overlap. The shared convergence gate supplies these pairs.
  This ranking makes no claim about the gate's relative drift criterion.
- For remaining pairs one design dominates if it is at least as good on
  every objective and strictly better on one. Opposing advantages are a
  trade-off. Identical point vectors tie.

Rank one contains all undominated designs. Remove that front and repeat.
IDs only order rows within a front. Ties are pairwise and can span fronts.
For example, intervals [3, 5], [1, 3] and [-1, 1] overlap in adjacent pairs,
but the first dominates the last when maximizing. The report projection
keeps one reason per row in order of reversal, overlap, then identity.
Use `RankedFit.ties` for the full list.

Exclude failed engineering screens before ranking. Unknown feasibility
stays unknown and prevents export to the Boolean-only report schema.
Reproduce with `python -m pytest -q tests/unit/club_fitting/test_pareto.py`.
The synthetic tests check the exact first front against exhaustive
comparisons and exercise overlap, reversal and the report boundary. They
provide no equipment or player validation.
