# UD-M-04: Make the F1 Cone Slope Match the Friction Angle It Is Given

| Field                    | Value                                                                                                                                                                                                                 |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-04`                                                                                                                                                                                                             |
| Severity                 | Medium                                                                                                                                                                                                                |
| Category                 | scientific-accuracy                                                                                                                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                                                                                                                  |
| Independent Verification | Not independently re-verified                                                                                                                                                                                         |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V                                                                                                                             |
| Suggested Issue Template | Physics                                                                                                                                                                                                               |
| Suggested Labels         | `physics`, `needs-triage`                                                                                                                                                                                             |
| Size                     | M                                                                                                                                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                                                                                                                                       |
| Wave                     | 2                                                                                                                                                                                                                     |
| Depends On               | None                                                                                                                                                                                                                  |
| Related                  | `UD-M-05`                                                                                                                                                                                                             |
| Shares Files With        | `UD-M-03`                                                                                                                                                                                                             |
| Owner Decision Needed    | No                                                                                                                                                                                                                    |
| Prior Coverage           | Not in the prior reviews. The mismatch is documented inside the repository (`limit_states.py`, `f1_shear_cell.py`) as "a definition"; the contradiction with `constitutive.py` and the uncorrected consumers are not. |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                                                        |

## Locations

- `src/bunkershot3d/calibration/f1_continuum.py` (lines 349-390)
- `src/bunkershot3d/calibration/f1_repose.py` (lines 19)
- `src/bunkershot3d/calibration/f1_shear_cell.py` (lines 45-54, 52)
- `src/bunkershot3d/solvers/mpm/constitutive.py` (lines 112, 153-180, 156-161, 584)
- `src/bunkershot3d/solvers/mpm/limit_states.py` (lines 19-25, 22)
- `src/tools/bunker_shot_gui/crosstier_run.py` (lines 133-151, 135)
- `tests/bunkershot3d/calibration/test_f1_repose_8733.py` (lines 146)

## Problem

`drucker_prager_alpha` uses the three-dimensional compressive-meridian match
`α = √(2/3)·2 sin φ/(3 − sin φ)`, but F1's yield function and return map take the deviator and trace over
the **two** in-plane principal stresses. In that space the cone is Mohr–Coulomb at `sin φ* = √2 α`, so a
34° sand is simulated as a 31.94° sand. The function's docstring says the opposite, the calibration that
would correct it is never applied, and the cross-tier check feeds the same `SandState` to F0 (which uses
34°) and F1 (which enforces 31.94°).

## Evidence

`constitutive.py:156-161`:

```python
    ``alpha = sqrt(2/3) * 2 sin(phi) / (3 - sin(phi))`` -- the inner-cone
    (compressive-meridian) match to Mohr-Coulomb, as used by Klar et al.
    (2016) eq. (26).  The yield surface is written on the Kirchhoff stress
    as ``||dev(tau)|| + alpha tr(tau) <= 0``, so ``alpha`` is
    dimensionless and the same number serves plane strain and 3-D, which
    is what lets F1 and the F2 reference share one calibration.
```

`limit_states.py:19-25` contradicts it:

```python
F1's yield surface is written on the **two in-plane** principal Kirchhoff
stresses, so the plane-strain Coulomb criterion it enforces sits at an
equivalent friction angle ``phi* = asin(sqrt(2) alpha)``, which for every
sand preset in this package is 31.94 deg rather than the 34 deg passed to
```

`crosstier_run.py:135,150` builds both tiers from one state:

```python
        material=MaterialResponse.from_sand_state(state),
        ...
            material=SandContinuum.from_sand_state(state),
```

`calibrated_sand` / `calibrated_continuum` (`f1_continuum.py:349-390`) have no caller outside their own
module (grep over `src/bunkershot3d` and `src/tools`), and `calibration/configs/` contains no
`f1_continuum.yaml`.

Reproduction (`../evidence/UD-M/repro_dp_alpha.py.txt`; the repository's own return map and yield function, cohesionless,
three yielding trial strains per angle):

```python
for phi_deg in (25.0, 30.0, 34.0, 35.0, 40.0):
    alpha = c.drucker_prager_alpha(phi_deg)
    trial = np.array([[-0.020, +0.012], [-0.030, +0.010], [-0.004, 0.0035]])
    eps, yielded, capped = c.project_to_yield_surface(
        trial, shear_modulus_pa=mu, lame_lambda_pa=lam, alpha=alpha,
        tip_volumetric_strain=0.0, cap_volumetric_strain=-10.0)
    y = c.yield_function(eps, shear_modulus_pa=mu, lame_lambda_pa=lam, alpha=alpha,
                         tip_volumetric_strain=0.0)
    tau = 2.0 * mu * eps + lam * eps.sum(axis=1, keepdims=True)  # principal Kirchhoff stress
    s1, s2 = tau.max(axis=1), tau.min(axis=1)
    phi_mob = np.degrees(np.arcsin((s1 - s2) / (-(s1 + s2))))   # Mohr-Coulomb mobilised angle
```

```text
 phi_in  alpha(code)  sin(phi)/sqrt2  phi_mobilised  tan ratio   yield fn
   25.0     0.267765        0.298836         22.252     0.8774   1.18e-11
   30.0     0.326599        0.353553         27.509     0.9020   5.82e-11
   34.0     0.374121        0.395409         31.944     0.9244   9.09e-12
   35.0     0.386019        0.405580         33.087     0.9305   3.64e-12
   40.0     0.445300        0.454519         39.032     0.9662   5.82e-11

Check: with alpha = sin(phi)/sqrt(2) the same return map mobilises phi exactly
30.0 30.000000000000004
35.0 34.99999999999999
```

## Why It Is Wrong

For a two-component stress `(τ1, τ2)`, `‖dev τ‖ = |τ1 − τ2|/√2` and `tr τ = τ1 + τ2`, so
`‖dev τ‖ + α tr τ = 0` is `|τ1 − τ2| = √2 α · (−(τ1 + τ2))`, i.e. Mohr–Coulomb with `sin φ* = √2 α`. The
exact match is `α = sin φ/√2`. The same `α` does **not** serve a three-dimensional cone in plane strain
either: with the deviatoric (volume-preserving) flow this model uses, the out-of-plane deviator vanishes
at the limit state, `tr τ = 3(τ1 + τ2)/2`, and the mobilised angle satisfies `sin φ_ps = (3/√2) α`, which
for 34° is 0.794 (52.5°) — derivation, not run, because no 3-D tier exists in the repository. So "one
calibration carries between tiers" cannot hold for one shared `α`.

## Impact

- Every default F1 run is weaker in `tan φ` than the sand it is labelled with: 12 % at 25°, 7.6 % at the
  34° every preset carries, 3 % at 40°. At 34° the Rankine passive coefficient drops from 3.54 to 3.25.
- The cross-tier check compares F0 at 34° with F1 at 31.94°. F0's scale moves about 12.6 % per degree
  (`studies.friction_angle_leverage_per_degree()` = 0.126), so the tiers differ by roughly a quarter from
  material definition alone — the size of the declared ±25 % agreement band.
- Provenance: an F1 result stamped `friction_angle_deg = 34` describes a different material.

## Fix Specification

1. Add `plane_strain_alpha(friction_angle_deg) = sin φ/√2` to `constitutive.py`; keep
   `drucker_prager_alpha` for a future 3-D tier and rename its docstring claim to "three-dimensional
   compressive-meridian match; not valid for the two-component formulation".
2. `SandContinuum.from_sand_state` (`constitutive.py:584`) must call `plane_strain_alpha` while
   `PLANE_STRAIN_DIMENSION == 2`. Above 43.68° (`PLANE_STRAIN_CROSSOVER_ANGLE_DEG`) the present slope is
   too strong instead of too weak; the new function removes both errors.
3. `limit_states.rankine_limits`: unchanged formula (`sin φ* = √2 α`), now returning `φ* = φ`; update the
   31.94° prose (`limit_states.py:22,132`, `f1_shear_cell.py:52,160,184`, `f1_repose.py:19,31,59,148`) and
   the tests that pin it (`test_f1_repose_8733.py:146,168,185`). The F1 repose drift table in `f1_repose.py`
   was run at 31.94° and has to be rerun or labelled with the angle it used.
4. `f1_shear_cell.plane_strain_friction_angle_deg` and its inverse become identities under the new slope;
   keep them, defined through `plane_strain_alpha`, and update `PLANE_STRAIN_CROSSOVER_ANGLE_DEG` prose.
5. Record both angles (`friction_angle_deg`, `plane_strain_friction_angle_deg`) in the F1 run manifest.
6. Regenerate anything read off F1 (UD-M-05).

If the owners prefer to keep Klar's slope, the alternative is to make the _label_ honest: have
`cross_tier_check` build F1 from `friction_angle_for_plane_strain_angle_deg(state.friction_angle_deg)`
and stamp `phi*` on every F1 verdict. Either way the docstring at `constitutive.py:156-161` must change.

## Tests to Add

- `test_the_cone_enforces_the_angle_it_is_given`: for φ in 25…40°, the mobilised angle of a returned state
  equals φ to 1e-9.
- `test_cross_tier_tiers_share_one_mohr_coulomb_angle`: the F1 material built by `cross_tier_check`
  satisfies `asin(√2 α) == state.friction_angle_deg`.

## Acceptance Criteria

- [ ] With `plane_strain_alpha` in place of `drucker_prager_alpha`, the reproduction table shows `phi_mobilised == phi_in` for all rows, and `SandContinuum.from_sand_state(...).alpha` equals `plane_strain_alpha(sand.friction_angle_deg)`.
- [ ] No docstring claims one `alpha` serves both formulations.
- [ ] F1 passive-wall verification still passes at its existing tolerance against the updated closed form.

## Size and Dependencies

M. Do before regenerating UD-M-05. Touches pinned numbers in `tests/bunkershot3d/solvers/mpm/` and
`tests/bunkershot3d/calibration/`.

## Reproduction Scripts

- [`repro_dp_alpha.py.txt`](../evidence/UD-M/repro_dp_alpha.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
