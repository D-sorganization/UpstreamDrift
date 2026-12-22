# UD-M-11: Use the Analogue's Own Bulk Density in the Documented Quikrete Cross-Check

| Field                    | Value                                                                                     |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-11`                                                                                 |
| Severity                 | Low                                                                                       |
| Category                 | docs-vs-code                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                      |
| Independent Verification | Not independently re-verified                                                             |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V |
| Suggested Issue Template | Bug                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                     |
| Size                     | S                                                                                         |
| Suggested Assignee       | Low-level agent                                                                           |
| Wave                     | 3                                                                                         |
| Depends On               | None                                                                                      |
| Related                  | None                                                                                      |
| Shares Files With        | `UD-M-05`, `UD-M-08`, `UD-M-10`                                                           |
| Owner Decision Needed    | No                                                                                        |
| Prior Coverage           | None.                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                            |

## Locations

- `src/bunkershot3d/metrics/divot.py` (lines 645-646)
- `src/bunkershot3d/solvers/coefficients.py` (lines 58-61)
- `src/bunkershot3d/vandv/studies.py` (lines 82-89, 88-89)
- `tests/bunkershot3d/solvers/test_coefficients.py` (lines 162-163, 162-173, 162-178)

## Problem

The coefficient module documents an independent cross-check of the scaling cubic against a plate measurement
on Quikrete sand, evaluated at `rho_c = 1550 kg/m^3` ("2.11 N/cm^3 ... a 4.6% independent cross-check").
1550 is the density of a different material, the Covia Signature 500 bunker sand. The validation study that
forms the same comparison uses the analogue's own `0.6 × 2600 = 1560 kg/m^3` and gets 2.127 N/cm³, 5.3 %
from the measured 2.02.

## Evidence

`coefficients.py:58-61`:

```python
* With ``rho_c = 1550 kg/m^3`` and ``Phi = 34 deg`` that gives
  ``2.11 N/cm^3``, against the ``2.02 N/cm^3`` measured on the Quikrete
  medium-sand analogue: a 4.6% independent cross-check between the
  material-scaling cubic and the plate measurement.
```

`test_coefficients.py:162-163` says where 1550 comes from:

```python
        # Quikrete medium sand: Phi = 34 deg, and the addendum's 1550
        # kg/m^3 bunker-sand bulk density. The measured alpha_z(0, pi/2)
```

`divot.py:645-646`: "The measured Covia Signature 500 bunker sand is 1550 kg/m^3 (research addendum)."

`studies.py:88-89`:

```python
QUIKRETE_BULK_DENSITY_KG_M3 = QUIKRETE_PACKING_FRACTION * QUIKRETE_GRAIN_DENSITY_KG_M3
"""``rho_c = phi rho_grain`` for the analogue: 1560 kg/m^3."""
```

`../evidence/UD-M/check_misc.py.txt` output:

```text
predicted alpha_z at rho_c=1550, Phi=34: 2.1134 N/cm^3  (measured analogue 2.02; E=+0.0934, +4.62 %)
predicted alpha_z at rho_c=1560, Phi=34: 2.1270 N/cm^3  (measured analogue 2.02; E=+0.1070, +5.30 %)
```

## Why It Is Wrong

A cross-check of a prediction for one sand against a measurement on that sand has to use that sand's
density. The docstring and the test mix two materials, and their 4.6 % is not the figure the package's own
study computes. The effect is small: 10 kg/m³ is far inside the input uncertainty (`u_input` = 0.278 N/cm³
makes the comparison noise-limited either way), so no conclusion changes.

## Impact

A reader checking the 4.6 % figure against `plate_response_comparisons()` gets 5.3 %.

## Fix Specification

1. `coefficients.py:58-61`: change to `rho_c = 1560 kg/m^3` (packing fraction 0.6 × grain density
   2600 kg/m³), `2.13 N/cm^3` and `5.3%`.
2. `test_coefficients.py:162-173`: use 1560.0 in both places and correct the comment. The assertion
   (`approx(2.02, rel=0.10)`) stays as it is and still passes.
3. Do not change `studies.py`, and do not touch the other uses of 1550, which are about bunker sand.

## Tests to Add

- `test_the_documented_cross_check_is_the_computed_one` in `tests/bunkershot3d/vandv/test_validation.py`:
  `predicted_alpha_z_n_per_cm3(bulk_density_kg_m3=QUIKRETE_BULK_DENSITY_KG_M3, friction_angle_deg=34.0)`
  equals 2.127 to 1e-3.

## Acceptance Criteria

- [ ] The docstring, the coefficient test and `studies.py` use one density for the Quikrete analogue and quote one predicted value.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`check_misc.py.txt`](../evidence/UD-M/check_misc.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
