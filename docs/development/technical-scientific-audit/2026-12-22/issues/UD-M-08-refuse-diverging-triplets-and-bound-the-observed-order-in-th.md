# UD-M-08: Refuse Diverging Triplets and Bound the Observed Order in the GCI

| Field                    | Value                                                                                                                                                      |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-08`                                                                                                                                                  |
| Severity                 | Medium                                                                                                                                                     |
| Category                 | numerical-method                                                                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                                                       |
| Independent Verification | Not independently re-verified                                                                                                                              |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V                                                                  |
| Suggested Issue Template | Physics                                                                                                                                                    |
| Suggested Labels         | `physics`, `needs-triage`                                                                                                                                  |
| Size                     | S                                                                                                                                                          |
| Suggested Assignee       | Low-level agent                                                                                                                                            |
| Wave                     | 2                                                                                                                                                          |
| Depends On               | None                                                                                                                                                       |
| Related                  | None                                                                                                                                                       |
| Shares Files With        | `UD-M-11`                                                                                                                                                  |
| Owner Decision Needed    | No                                                                                                                                                         |
| Prior Coverage           | The 2026-10-16 review (`README.md:181`) judged the module textbook-faithful; that holds for a converging triplet. The cases below were not examined there. |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                             |

## Locations

- `src/bunkershot3d/solvers/mpm/order_of_accuracy.py` (lines 1026)
- `src/bunkershot3d/vandv/budget.py` (lines 295-301, 89-94)
- `src/bunkershot3d/vandv/gci.py` (lines 277-293, 389-396, 470-493, 493, 594-597, 594-607, 599-607)
- `src/bunkershot3d/vandv/studies.py` (lines 281)

## Problem

`grid_convergence_index` classifies a triplet as diverging but still returns a finite `gci_fine`, and
`GCIResult.standard_numerical_uncertainty`, `GCIStudy.worst_gci` and `GCIStudy.numerical_uncertainty`
return numbers for it. The observed order is also used unbounded, so a triplet that happens to give
p = 12 yields an uncertainty band thousands of times smaller than the last observed change.

## Evidence

`gci.py:277-293` — the sign of the log is discarded, so a rate of divergence becomes a positive "order":

```python
    magnitude = abs(signed_ratio)
    ...
    order = abs(log_magnitude) / log_r21
    ...
        updated = abs(log_magnitude + _q_term(order, r21, r32, sign)) / log_r21
```

`gci.py:493` computes the band for every class:

```python
        gci_fine=FACTOR_OF_SAFETY_THREE_GRID * error_21 / amplification,
```

`gci.py:599-607` aggregates without looking at the class:

```python
    def numerical_uncertainty(self) -> float:
        ...
        return max(result.standard_numerical_uncertainty for result in self.results)
```

Reproduction (`../evidence/UD-M/repro_gci.py.txt`; cell sizes 1, 2, 4):

```python
def run(label, values, hs=(1.0, 2.0, 4.0)):
    sols = [gci.GridSolution(h, v) for h, v in zip(hs, values)]
    r = gci.grid_convergence_index(sols, quantity=label)
    study = gci.GCIStudy(results=(r,))
    ...
run("2nd order convergent", (1.01, 1.04, 1.16))
r_div = run("monotone divergence", (1.21, 1.05, 1.01))          # differences grow 4x per refinement
run("apparent order 12", (1.0, 1.0 + 1e-6, 1.0 + 1e-6 + 4096e-6))
run("apparent order 0.2", (1.0, 1.1, 1.0 + 0.1 + 0.1 * 2**0.2))
```

```text
2nd order convergent         phi(fine,med,coarse)=(1.01, 1.04, 1.16)  class=monotonic                p=  2.000  GCI_fine=1.238e-02  u_h=6.250e-03  study.u_num=6.250e-03
monotone divergence          phi(fine,med,coarse)=(1.21, 1.05, 1.01)  class=monotonic_divergence     p=  2.000  GCI_fine=5.510e-02  u_h=3.333e-02  study.u_num=3.333e-02
apparent order 12            phi(fine,med,coarse)=(1.0, 1.000001, 1.004097)  class=monotonic                p= 12.000  GCI_fine=3.053e-10  u_h=1.526e-10  study.u_num=1.526e-10
apparent order 0.2           phi(fine,med,coarse)=(1.0, 1.1, 1.2148698354997036)  class=monotonic                p=  0.200  GCI_fine=8.406e-01  u_h=4.203e-01  study.u_num=4.203e-01
budget.from_gci refused the divergent study: the GCI study for 'monotone divergence' came back monotonic_divergence -- it div
```

The repository produces a diverging study of its own. `column_temporal_convergence(material, transits=4.0)`,
which `test_verification.py:503-516` runs to show the divergence, reports (`../evidence/UD-M/repro_gci_in_repo.py.txt`):

```text
temporal, 4 transit(s) [4s]: F1 elastic column mean vertical stress, temporal band only (dx fixed at 3 mm): phi1=-5.55496, p=0.434, r21=2, GCI=141.197% (u_h=3.922), monotonic_divergence over 3 grids
```

## Why It Is Wrong

- **Divergence.** For the second row the solution changed by 13.2 % between the two finest grids and the
  change is growing, yet the reported band is 5.5 %. Richardson extrapolation assumes the error shrinks as
  `h^p`; when it grows, `1.25 e_a / (r^p − 1)` is not an error estimate at all, and a faster divergence
  gives a larger `p` and a _smaller_ band. Celik et al. (2008) apply the procedure only to converging
  sequences.
- **Unbounded order.** In the third row the last observed change is 1e-6 and the band is 3e-10 because
  `r^p − 1 = 4095`. An observed order six times the formal order of any scheme in this package is noise or
  a non-asymptotic grid, not super-convergence. The usual safeguard (Roache; Oberkampf and Roy, 2010) is
  to use `Fs = 1.25` only when the observed order is within about 10 % of the formal order, and otherwise
  `Fs = 3` with `p = min(max(0.5, p_obs), p_formal)`.
- Refutation attempted: `UncertaintyTerm.from_gci` does refuse the two divergence classes
  (`budget.py:295-301`), so the budget path is protected against the first problem. It accepts the p = 12
  result, and the direct properties and `GCIStudy` aggregates are unguarded. `GCIResult.summary()` prints
  the class name but still prints `GCI=` and `u_h=` beside it. `TemporalStudy.summary()` does say "NOT
  converging" above that line, so that report is contradictory rather than silent.

## Impact

`grid_convergence_index` is called by the F1 column study (`src/bunkershot3d/solvers/mpm/verification.py:769`), the F1
temporal study (`src/bunkershot3d/solvers/mpm/order_of_accuracy.py:1026`) and the F0 surface study
(`src/bunkershot3d/vandv/studies.py:281`). Each reports the result's `summary()`. A diverging or non-asymptotic study
therefore prints a plausible percentage, and `GCIStudy.numerical_uncertainty` — documented as the `u_num`
that "feeds a validation interval" — returns it. No in-repository caller consumes that property today, so
the present exposure is reports and any external caller.

## Fix Specification

1. Add `GCIResult.is_divergent` (true for both divergence classes).
2. Make `expanded_numerical_uncertainty` and `standard_numerical_uncertainty` raise
   `SolutionVerificationError("... diverged under refinement; no discretisation uncertainty exists")` when
   `is_divergent`. `GCIStudy.numerical_uncertainty` then raises through them. `GCIStudy.worst_gci` reads
   `gci_fine` directly (`gci.py:594-597`), so give it its own check. Add
   `GCIStudy.diverged_quantities: tuple[str, ...]` so a caller can report which.
3. `summary()` must keep working for a diverged study, because `TemporalStudy.summary()` and the test
   messages call it. In `GCIResult.summary()` print `DIVERGED — no uncertainty estimate` instead of the
   `GCI=… (u_h=…)` fragment for those classes; in `GCIStudy.summary()` print the diverged quantities
   instead of `worst GCI` when there are any. Replace the private `_DIVERGENT` set in `budget.py:89-94` with
   `is_divergent`.
4. Add a keyword `formal_order: float | None = None` to `grid_convergence_index`. When given, apply the
   safeguard: if `|p_obs − p_f| / p_f <= 0.1` use `p_f` with `Fs = 1.25`; otherwise use
   `p = min(max(0.5, p_obs), p_f)` with `Fs = 3.0`. Record `observed_order`, `order_used` and
   `order_limited: bool` on the result.
5. Pass the formal order from the three callers: `2.0` in `studies.py:281` (the quadrature order asserted
   by `test_the_apparent_order_matches_the_quadrature_order`), `1.0` in `order_of_accuracy.py:1026` ("The
   scheme is formally first order in the step", `test_verification.py:487`), `2.0` in `verification.py:769`
   (spatial design order; the column is solved to static equilibrium). Expected effect on today's numbers:
   temporal band at 1 transit p = 1.214 → `p = 1`, `Fs = 3`, 0.473 % → 1.500 % (its test allows 2 %); column
   p = 1.72 → `Fs = 3`, 1.105 % → 2.651 % (its test allows 10 %); surface study unchanged. No tolerance has
   to move.
6. When `formal_order` is `None`, add a summary line "observed order not checked against a formal order".

## Tests to Add

- `test_a_diverging_triplet_has_no_uncertainty`: `(1.21, 1.05, 1.01)` — both uncertainty properties and
  `GCIStudy.numerical_uncertainty` raise.
- `test_a_super_convergent_triplet_is_limited`: the p = 12 triplet with `formal_order=2` returns
  `order_used == 2`, `factor_of_safety == 3.0` and `gci_fine == 3.0 * 1e-6 / 3`.
- `test_a_low_order_triplet_is_floored`: p = 0.2 with `formal_order=2` uses 0.5.
- Keep the existing closed-form cylinder test unchanged.

## Acceptance Criteria

- [ ] The diverging triplet raises instead of returning `u_h`; the p = 12 triplet with `formal_order=2` returns a band of 3 × (last observed change)/(r² − 1).
- [ ] `column_temporal_convergence(material, transits=4.0).summary()` prints no percentage band.
- [ ] All three in-repository callers pass a formal order.
- [ ] The convergent second-order case still returns p = 2.000 and GCI = 1.238 %.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`repro_gci.py.txt`](../evidence/UD-M/repro_gci.py.txt)
- [`repro_gci_in_repo.py.txt`](../evidence/UD-M/repro_gci_in_repo.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
