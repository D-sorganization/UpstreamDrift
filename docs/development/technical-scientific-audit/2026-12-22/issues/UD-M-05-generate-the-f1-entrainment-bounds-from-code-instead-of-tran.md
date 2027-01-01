# UD-M-05: Generate the F1 Entrainment Bounds From Code Instead of Transcribing Them

| Field                    | Value                                                                                                                                                                                                |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-05`                                                                                                                                                                                            |
| Severity                 | Medium                                                                                                                                                                                               |
| Category                 | validation-gap                                                                                                                                                                                       |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                                                                                                        |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V                                                                                                            |
| Suggested Issue Template | Bug                                                                                                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                                                                                |
| Size                     | M                                                                                                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                                                                                                      |
| Wave                     | 2                                                                                                                                                                                                    |
| Depends On               | `UD-M-01`, `UD-M-04`                                                                                                                                                                                 |
| Related                  | None                                                                                                                                                                                                 |
| Shares Files With        | `UD-M-11`                                                                                                                                                                                            |
| Owner Decision Needed    | No                                                                                                                                                                                                   |
| Prior Coverage           | None. The numbers are honestly labelled as a consistency correction between two uncalibrated tiers; that label is not the finding. The finding is that nothing in the repository can reproduce them. |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                                       |

## Locations

- `docs/spec/CHANGELOG_ARCHIVE.md` (lines 2767)
- `src/bunkershot3d/metrics/accelerated_mass.py` (lines 39, 8-13)
- `src/bunkershot3d/metrics/divot.py` (lines 238-275, 265-275, 674-678)
- `src/tools/bunker_shot_gui/uncertainty.py` (lines 15-22)
- `tests/bunkershot3d/metrics/test_divot.py` (lines 239)

## Problem

Every F0 ball launch divides the delivered impulse by an accelerated sand mass whose interval is the swept
prism times `F1_ENTRAINMENT_FACTOR_BOUNDS = (2.84, 3.90)`. The docstrings say F1 "measured" these as the
minimum and maximum of a "matched prism" ratio over nine F1 whole-shot marches. No function computes a
matched-prism ratio, no script runs the nine designs, no result file is archived, and no test regenerates
even one of them.

## Evidence

`accelerated_mass.py:39`:

```python
F1_ENTRAINMENT_FACTOR_BOUNDS: tuple[float, float] = (2.84, 3.90)
```

`divot.py:238-275` describes how they were obtained; the operative part is `:268-275`:

```python
the end of a truncated 12 ms window. Each ratio above is therefore taken at
**matched prism**: the instant F1's own accumulated prism equals the prism F0
reported for the same design, so both tiers are asked about the same amount of
swept sand. Over the nine designs whose marches reached that point the ratio
runs 2.845 (plugged bed) to 3.898 (16 mm sole), geometric mean 3.30 -- and the
bounds above are that min and max. The one design that did not reach matched
prism in 12 ms (-4 deg of attack, whose divot is 308 mm long) is excluded
rather than extrapolated.
```

Searches run from the repository root:

```text
$ grep -rn "2\.845\|3\.898" src docs tests scripts --include=*.py --include=*.md
src/bunkershot3d/metrics/divot.py:272:runs 2.845 (plugged bed) to 3.898 (16 mm sole), geometric mean 3.30 -- and the
src/bunkershot3d/metrics/accelerated_mass.py:8:F1 measured the shortfall at 2.845-3.898x over the workbench's design
docs/spec/CHANGELOG_ARCHIVE.md:2767:| 2026-08-29 | #8659 | Replaced the divot mass ball launch divides by ...

$ grep -rn "matched prism\|matched_prism\|entrainment_factor\b" src/bunkershot3d --include=*.py
src/bunkershot3d/metrics/divot.py:269:**matched prism**: the instant F1's own accumulated prism equals the prism F0
```

The change-log entry says the same at more length: ten whole-shot marches (`simulate_f1_shot`, dx = 4 mm, 12 ms)
"across attack -4/-8/-12 deg, marketed bounce 8/20 deg, sole 16/20/24 mm, firm/fluffy/plugged beds and
20/25 m/s", each reduced to the momentum-and-energy mass `P^2 / (2 T)`. Both records name the factor
levels, not which ten combinations were run, and neither points at a script or data file.

The tests that mention the constant (`tests/bunkershot3d/metrics/test_divot.py:239,508-536`) check that
it is exported and that the interval uses it; none recompute it.

## Why It Is Wrong

A number that enters every launch result must be regenerable, especially one read off a solver that is
still changing. Two findings in this report change what those marches would return:

- UD-M-01: `simulate_f1_shot` decelerates the head with a contact force that omits the push-out impulse,
  so the head in those marches kept momentum it had given to the sand.
- UD-M-04: the marches ran a 31.94° sand under a 34° label.

The package's own repose experiment adds a third: an F1 slope does not arrest
(`calibration/f1_repose.py:45-46`), which bears on how much sand is "moving" at the matched-prism instant.
With no generator, nobody can tell how far 2.84 and 3.90 move when any of these is fixed. The ratio is
also said to fall from "above 10 early" to "near 2 at the end" of a march (`divot.py:266-268`), so the
result depends strongly on the evaluation instant and on getting that instant right.

## Impact

The accelerated-mass interval is the only quantified term in the workbench's carry band
(`uncertainty.py:15-22`: `propagate_carry_band` re-runs launch and flight at each edge of the interval).
Launch speed, carry, the playability window and every design ranking built on them inherit two numbers
that cannot be checked. The honest labels keep this from being a validity claim; it remains a
reproducibility gap in the primary output path.

## Fix Specification

1. Add `bunkershot3d/solvers/mpm/entrainment.py` with
   `matched_prism_entrainment_ratio(shot: F1ShotResult, *, f0_prism_m2: float) -> float` implementing
   exactly the rule in `divot.py:238-275`, per unit out-of-plane width. Accumulated prism:
   `A(t) = ∫ depth ds` along F1's own sole path (trapezoidal, depth clipped at 0). Moving mass:
   `m(t) = |P|² / (2 T)` from the step diagnostics `linear_momentum_kg_m_s` and `kinetic_energy_j_per_m`.
   Find the first step at which `A(t)` reaches `f0_prism_m2` (linear interpolation between steps) and return
   `m / (ρ_bulk · f0_prism_m2)` there. Raise `SolverInputError` when the march never reaches it.
2. Add `entrainment_design_study() -> tuple[EntrainmentDesignResult, ...]` that declares the ten designs
   as data and returns the ratio, or the exclusion reason, for each. The recorded levels fit a
   one-factor-at-a-time design about a nominal of −8°, 20 mm sole, firm bed, 25 m/s and the workbench's
   default bounce: nominal; attack −4°, −12°; bounce 8°, 20°; sole 16, 24 mm; fluffy, plugged; 20 m/s
   (ten in all; cell size 4 mm, bed depth 80 mm, 12 ms window). That reading is an inference from the change log. If it does
   not reproduce 2.845 (plugged) and 3.898 (16 mm sole), record what it does give; do not tune it to match.
3. Commit the study output as `src/bunkershot3d/metrics/data/f1_entrainment_study.json` with the run
   manifest fields the package already emits (config hash, physics hash, git SHA, library versions).
4. Replace the literal at `accelerated_mass.py:39` with a loader that reads the min and max from that file
   and rounds outward to three significant figures. Keep the public name and type.
5. Rewrite the docstrings to say "computed by `entrainment_design_study`" and drop the word "measured".
6. Regenerate after UD-M-01 and UD-M-04 land, and record the before/after bounds in the PR description.

## Tests to Add

- `test_bounds_match_the_archived_study`: the constant equals the outward-rounded min/max of the JSON.
- `test_one_design_regenerates` (`slow`): rerun the cheapest design and assert its ratio matches the
  archived value to 1 %.
- `test_a_march_that_never_reaches_matched_prism_is_refused`.

## Acceptance Criteria

- [ ] `grep -rn "(2.84, 3.90)" src/bunkershot3d` returns nothing; the bounds come from an archived, hashed artifact.
- [ ] One command regenerates the artifact from a clean checkout.
- [ ] The docstrings name the generating function and the ten designs.

## Size and Dependencies

M. Depends on UD-M-01 and UD-M-04 for the final numbers; the generator and archive can land first with
today's solver, which also shows whether today's code still returns 2.845–3.898.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
