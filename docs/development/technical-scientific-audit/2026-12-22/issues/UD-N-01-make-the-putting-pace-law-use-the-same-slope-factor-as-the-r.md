# UD-N-01: Make the Putting Pace Law Use the Same Slope Factor as the Roll Integrator

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-01`                                                                                                        |
| Severity                 | High                                                                                                             |
| Category                 | scientific-accuracy                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Confirmed by independent verifier                                                                                |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Physics                                                                                                          |
| Suggested Labels         | `physics`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 1                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | `UD-N-03`, `UD-N-04`                                                                                             |
| Shares Files With        | None                                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Derived with sympy: a sphere rolling without slip has a = −μg − (5/7)g·slope. The planning law uses the full slope. Rolling a putt planned for 11.50 ft on a stimp-10 green gave 12.43 ft (2 % up), 12.77 (3 % up), 9.93 (2 % down) and 8.65 (3 % down, short of the hole), equal to the closed form; the 5/7 law gives 11.50 every time. With the law corrected in memory, `sg_study` expected putts at 10 ft on 3 % downhill fall from 1.69 to 1.47; 3 % uphill barely changes. **Correction:** the studio file `core_sg.js` is generated for pure side slopes (`aspect_deg` 90), not up/downhill, so it changes only through simulated aim misreads. The hour-long regeneration is still needed, but the shift there should be much smaller. Even corrected, 3 ft remains the largest default pace and is still chosen at 10 ft downhill.

## Locations

- `scripts/generate_studio_sg.py`
- `src/apps/putting_studio/js/core_sg.js`
- `src/shared/python/putting_analytics/batch_roll.py` (lines 160-164, 161)
- `src/shared/python/putting_analytics/roll_model.py` (lines 5-9, 53-61, 57)
- `src/shared/python/putting_analytics/skill_roll_model.py` (lines 127-142, 139)
- `src/shared/python/putting_dynamics/friction.py`
- `src/shared/python/putting_dynamics/solver.py` (lines 202)
- `tests/apps/putting_studio/test_core_sg.py`

## Problem

Every putting-analytics study plans a stroke as "roll `pace_ft_past` feet beyond the hole" and converts that
to a start speed with `v0² = 2 g (mu_r + dh/dx)(d + pace)`. The integrator that then rolls the ball uses
`a = −mu g − (5/7) g dh/dx` (rolling sphere). The planning law therefore uses the full slope term where the
physics uses 5/7 of it. On any sloped green the ball does not finish where the action says: uphill putts
run long, downhill putts come up short — a perfectly struck, perfectly read 10 ft putt down a 3 % slope at
"1.5 ft past" stops 1.35 ft **short** of the hole.

## Evidence

`roll_model.py:5-9` (module docstring) and `:57`:

```python
``pace_ft_past`` maps to a start speed through the constant-deceleration
roll law, using the base rolling resistance plus the along-line grade at the
ball: ``v0**2 = 2 g (mu_r0 + dh/dx) (d + pace)``. That is exact for a pure
roll on a uniform plane with no grain or speed dependence, and a monotone
nominal otherwise; the optimiser searches pace, so it needs no more.
...
        decel = friction.mu_roll0 + height.gradient(0, 0)[0]
```

`skill_roll_model.py:139`: `decel = green.mu_roll / read.stimp_ratio - grade * np.cos(aspect)`.
`batch_roll.py:160-164` (the integrator these speeds are fed to):

```python
    roll_g: float | np.ndarray = (
        5.0 / 7.0 if sliding is None else np.where(sliding, 1.0, 5.0 / 7.0)
    )
    out[2] = -drag * vx - _G * roll_g * gx
    out[3] = -drag * vy - _G * roll_g * gy
```

Reproduction `../evidence/UD-N/t9_pace_law.py.txt` (free roll, hole moved out of the way; then the same putt with the cup):

```python
model = BatchRollModel(surf)                      # stimp 10 planar green
v0 = model.nominal_speed_mps(10.0, 1.5)           # planned: 11.5 ft of roll
start = np.array([[0.0], [0.0], [v0], [0.0], [v0]])
res = roll_batch(start, surf, (1000.0, 1000.0), model.capture)
holed = model.simulate(10.0, PuttAction(0.0, 1.5), 1, 0).holed[0]
```

```
slope            planned roll  actual roll  actual finish vs hole   make-rate with cup (n=1)
flat              11.50 ft      11.50 ft    +1.50 ft               True
2% uphill         11.50 ft      12.43 ft    +2.43 ft               True
3% uphill         11.50 ft      12.77 ft    +2.77 ft               True
2% downhill       11.50 ft       9.93 ft    -0.07 ft               True
3% downhill       11.50 ft       8.65 ft    -1.35 ft               False
```

Effect on the public service (`../evidence/UD-N/t9b_sg_downhill.py.txt`, `sg_study` with default paces 0.5/1.5/3.0 ft, n = 400):

```
flat: E(10 ft) = 1.579; (E, chosen pace) at 4/6/10/20 ft: (1.103, 1.5), (1.265, 1.5), (1.579, 1.5), (1.929, 0.5)
3% downhill (falls toward hole): E(10 ft) = 1.686; (E, chosen pace) at 4/6/10/20 ft: (1.05, 3.0), (1.295, 3.0), (1.686, 3.0), (2.01, 3.0)
3% uphill: E(10 ft) = 1.665; (E, chosen pace) at 4/6/10/20 ft: (1.174, 1.5), (1.346, 0.5), (1.665, 0.5), (2.068, 0.5)
```

Downhill the optimiser is pinned at the largest pace in the grid at every distance (the true optimum lies
outside the search set); uphill it is pinned at the smallest.
Refutation attempts: the docstring's caveat ("the optimiser searches pace, so it needs no more") does not
cover fixed-habit policies (`solve_expected_putts(..., lambda d: PuttAction(0, 1.5))`, used by
`calibration.compare_expected_putts`), the reported `pace_ft_past` labels, or a pace grid that cannot reach
the hole. Start state is pure rolling (5th state component = speed), so no skid explains the gap. The
corrected law reproduces the planned roll exactly (`../evidence/UD-N/t9c_pace_fix_check.py.txt`: 11.500 ft on flat, ±3 %, −5 %).

## Why It Is Wrong

For a sphere rolling without slipping on a plane of gradient `s` along the line, with rolling resistance
`mu`, Newton plus the no-slip constraint give `a = −mu g − (5/7) g s` (solid sphere, I = 2/5 m r²); this is
the repository's own ODE (`solver.py:202`, `batch_roll.py:161`). Constant deceleration from `v0` to rest
over distance `L` gives `v0² = 2 g (mu + (5/7) s) L`, not `2 g (mu + s) L`. The actual roll is
`L · (mu + s)/(mu + (5/7) s)`: for mu = 0.056, s = −0.03 that is 0.752 L (8.65 ft of a planned 11.5 ft).

## Impact

All slope-dependent outputs of `putting_analytics`: `sg_study` curves and "optimal pace" per distance,
`optimize_putt`, `misread_cost`, `library_study`, the MCP putting analytics tools, the desktop SG panel, and
the generated studio data (`src/apps/putting_studio/js/core_sg.js`, produced by
`scripts/generate_studio_sg.py` for 2 % and 4 % slopes). Error grows with |slope|/mu: ±8 % of roll at 2 %,
+11 %/−25 % at 3 % on a stimp-10 green, larger on faster greens. Flat-green results (including the preset
calibration) are unaffected. The downhill precondition `decel > 0` also rejects greens that are physically
puttable (rejects when `s < −mu`; physics only requires `s > −(7/5) mu`).

## Fix Specification

1. Add one named constant `ROLLING_SLOPE_FACTOR = 5.0 / 7.0` to `src/shared/python/putting_dynamics/friction.py` (export it from `putting_dynamics/__init__.py`) with a comment "solid sphere rolling without slipping: a = (5/7) g sin(theta)".
2. Replace the literals in `putting_dynamics/solver.py:202` and `putting_analytics/batch_roll.py:161` by that constant (no behaviour change).
3. `putting_analytics/roll_model.py:57`: `decel = friction.mu_roll0 + ROLLING_SLOPE_FACTOR * height.gradient(0, 0)[0]`.
4. `putting_analytics/skill_roll_model.py:139`: `decel = green.mu_roll / read.stimp_ratio - ROLLING_SLOPE_FACTOR * grade * np.cos(aspect)`.
5. Update both docstrings to `v0**2 = 2 g (mu_r + (5/7) dh/dx)(d + pace)`.
6. Regenerate `src/apps/putting_studio/js/core_sg.js` with `scripts/generate_studio_sg.py` and update `tests/apps/putting_studio/test_core_sg.py` expectations; regenerate any other stored putting fixtures that were produced on a non-zero slope (search for `slope_pct`/`grade_pct` in fixtures). Flat fixtures must not change — verify by diff.
7. Do not "fix" this by widening the default pace grid or by loosening tolerances in slope tests.
8. Record the change in the calculation reference (`manuals/upstreamdrift` putting chapter, if it states the pace law) and run `python3 -m scripts.check_design_manual_governance`.

## Tests to Add

- `tests/unit/putting_analytics/test_roll_model.py::test_planned_pace_is_exact_on_uniform_slopes`: for grade ∈ {0, 2, 3, 5} % uphill and downhill on a stimp-10 planar surface, roll one ball at `nominal_speed_mps(10.0, 1.5)` with the hole placed far away and assert rest distance = 11.5 ft within 0.02 ft (closed form).
- `tests/unit/putting_analytics/test_skill_roll_model.py::test_nominal_speeds_match_batch_law_on_slopes`: `nominal_speeds_mps` with a perfect read equals `BatchRollModel.nominal_speed_mps` to 1e-12 for the same planar green.
- `tests/unit/putting_analytics/test_service_sg.py::test_downhill_optimal_pace_is_interior`: `sg_study` on a 3 % downhill green with paces `[0.5, 1.5, 3.0, 5.0]` does not select the largest pace at 10 ft.

## Acceptance Criteria

- [ ] `../evidence/UD-N/t9_pace_law.py.txt`-style check prints 11.50 ft actual roll for every slope.
- [ ] One constant defines the rolling slope factor; `grep -rn "5.0 / 7.0" src/shared/python/putting_*` returns only its definition.
- [ ] Studio SG data regenerated; flat-green entries byte-identical to before.
- [ ] Docstrings state the corrected law.

## Size and Dependencies

S for the code (≈20 lines) plus regenerated data; land before UD-N-03/04 so all putting modules share the constant.

## Reproduction Scripts

- [`t9_pace_law.py.txt`](../evidence/UD-N/t9_pace_law.py.txt)
- [`t9b_sg_downhill.py.txt`](../evidence/UD-N/t9b_sg_downhill.py.txt)
- [`t9c_pace_fix_check.py.txt`](../evidence/UD-N/t9c_pace_fix_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
