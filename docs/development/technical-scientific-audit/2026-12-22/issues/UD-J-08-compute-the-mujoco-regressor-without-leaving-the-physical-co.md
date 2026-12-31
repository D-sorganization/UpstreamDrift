# UD-J-08: Compute the MuJoCo Regressor Without Leaving the Physical-Consistency Cone

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-08`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | numerical-method                                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation   |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-J-09`                                                                                                 |
| Shares Files With        | `UD-J-09`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | overlaps F-UD-042 (still present; rated Low/performance there — the correctness consequence below is new) |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/estimation/mosaic/mujoco_regressor.py` (lines 220-221, 221, 503-557)
- `tests/unit/estimation/mosaic/test_mujoco_regressor.py` (lines 128)

## Problem

`compute_regressor` differentiates `mj_inverse` with central differences in the spatial parameters using an
absolute step `h_step = 1e-6`. Each perturbed parameter vector is converted back to MuJoCo
mass/COM/principal inertia by `spatial_to_mujoco_parameters`, which clips negative principal moments to zero.
For a body whose centroidal inertia is of order 1e-6 kg·m² or less, the minus-side perturbation is clipped,
the map stops being linear, and the inertia columns of `Y` are wrong by order one. In addition the docstrings
state `tau = Y @ pi`, which is false for any model with joint armature, damping or stiffness.

## Evidence

`mujoco_regressor.py:220-221` and `:504-506`, `:552`:

```python
    eigvals, eigvecs = np.linalg.eigh(I_c)
    eigvals = np.maximum(eigvals, 0.0)
...
        self, q: FloatArray, v: FloatArray, a: FloatArray, h_step: float = 1e-6
    ) -> FloatArray:
        """Compute the regressor matrix Y(q, v, a) such that tau = Y @ pi."""
...
                    Y_full[:, col] = (tau_plus - tau_minus) / (2.0 * h_step)
```

`../evidence/UD-J/run.sh.txt r01_mujoco_regressor.py` (3-link chain; the exact regressor does not depend on π, so the well-scaled
model's `Y` is the reference):

```
=== (b) tau = Y @ pi with joint armature + damping ===
extra=''                                            tau_direct=[29.815081  9.64636   1.20617 ]  Y@pi=[29.815081  9.64636   1.20617 ]  max|diff|=3.399e-09
extra='armature="0.05"'                             tau_direct=[29.965081  9.69636   1.00617 ]  Y@pi=[29.815081  9.64636   1.20617 ]  max|diff|=2.000e-01
extra='damping="0.8"'                               tau_direct=[30.615081  8.04636   1.60617 ]  Y@pi=[29.815081  9.64636   1.20617 ]  max|diff|=1.600e+00
extra='armature="0.05" damping="0.8" stiffness="5"' tau_direct=[32.265081  5.59636   5.40617 ]  Y@pi=[29.815081  9.64636   1.20617 ]  max|diff|=4.200e+00
=== (c) small-inertia body, default h_step=1e-6 ===
m2=1.0    I2=0.005 0.02 0.02      max|tau - Y pi|=3.399e-09  max|Y - Y_ref|=0.000e+00  worst col=(np.int64(0), np.int64(0))
m2=0.02   I2=2e-7 5e-7 5e-7       max|tau - Y pi|=1.600e-03  max|Y - Y_ref|=1.000e+00  worst col=(np.int64(0), np.int64(19))
m2=0.002  I2=2e-8 5e-8 5e-8       max|tau - Y pi|=1.524e-04  max|Y - Y_ref|=1.900e+00  worst col=(np.int64(0), np.int64(19))
```

Refutation attempt: `test_regression_torque_reproduction` and `test_planar_oracle_conformance`
(`tests/unit/estimation/mosaic/test_mujoco_regressor.py:128`, `:154`) use bodies with inertias ≥ 1e-3 and no
passive joint terms. No module under `src/` instantiates `MujocoRegressorModel` (tests only), which is why
this is Medium and not High.

## Why It Is Wrong

Inverse dynamics is exactly linear in the ten spatial parameters of each body
(`τ = Y(q, v, a) π`, Atkeson, An and Hollerbach 1986), so column `k` of body `b` is
`τ(π = e_{b,k}) − τ(π = 0)` evaluated with gravity handled consistently — no step is needed. A finite
difference is exact only while the perturbed points stay inside the domain where the conversion is linear;
clipping eigenvalues breaks that. Column 19 is `I_zz` of the second body: centroidal `I_zz = 5e-7`, step 1e-6.
Golf-club shaft segments, hands and fingers are in this range. Armature (`M += diag(armature)`), damping and
spring terms are part of `qfrc_inverse` but not functions of π.

## Impact

Any identification run through the MuJoCo provider on a model with light or slender bodies gets wrong
Jacobian columns for exactly the parameters that are hardest to identify; models with armature or damping get
a biased dynamics residual (0.2–4.2 N·m in the example). Currently reachable only through the public class
and its tests.

## Fix Specification

1. Replace the finite difference by exact linear evaluation. For each moving body and each `k`, the column is
   `τ(π_ref + s e_k) − τ(π_ref)` divided by `s`, where `π_ref` is a fixed strictly physically consistent
   reference for that body (`m = 1`, `c = 0`, `I_c = I₃`) and `s` is chosen so that `π_ref + s e_k` stays
   consistent (`s = 0.25` for all ten directions with this reference: verify with
   `inertial.pseudo_inertia` eigenvalues > 0 in a unit test). Because the map is linear, the result is
   independent of `π_ref` and `s`.
2. While evaluating a column for body `b`, set all **other** bodies to their own reference parameters only if
   needed for consistency; simpler and equally exact: keep the other bodies at their current values and use
   one forward difference per column from the reference state of body `b` (11 `mj_inverse` calls per body
   instead of 20).
3. Remove the `h_step` argument (keep it accepted and ignored for one release with a `DeprecationWarning`).
4. In `spatial_to_mujoco_parameters`, raise `ValueError` if any eigenvalue is below `−1e-12 × max(|eig|, 1e-12)`
   instead of clipping silently; clip only round-off negatives.
5. Passive terms: MuJoCo computes `qfrc_inverse = M_total a + qfrc_bias − qfrc_passive − qfrc_constraint`
   with armature inside `M_total`. Add `rigid_body_inverse_dynamics(q, v, a)` returning
   `qfrc_inverse + data.qfrc_passive − model.dof_armature * a` and use it for every regressor column and for
   the identity `τ_rigid = Y π`; keep `inverse_dynamics` returning the full `qfrc_inverse` and correct its
   docstring. (Check against `r01`: armature 0.05 gives a difference of `0.05·a`, damping 0.8 gives `0.8·v`.)
   State in the class docstring that `Y π` is rigid-body inverse dynamics only.
6. Restore model parameters in a `finally` block as now.

## Tests to Add

`tests/unit/estimation/mosaic/test_mujoco_regressor.py`:

- `test_regressor_independent_of_body_scale`: models with body-2 inertia 2e-2, 5e-7 and 5e-8 give identical
  `Y` (`atol=1e-9`).
- `test_regressor_matches_pinocchio_light_body` (skip if Pinocchio absent): compare with
  `pin.computeJointTorqueRegressor` after the documented column permutation, `atol=1e-9`.
- `test_rigid_body_identity_with_armature_and_damping`: `Y π + passive == mj_inverse` to `1e-9`.
- `test_spatial_to_mujoco_rejects_non_psd`.

## Acceptance Criteria

- [ ] `max|Y − Y_ref| ≤ 1e-9` for the light-body cases of `r01`.
- [ ] No absolute finite-difference step remains in `compute_regressor`.
- [ ] `τ = Y π + passive` holds to 1e-9 with armature, damping and stiffness present.

## Size and Dependencies

M (about 200 lines). Closes F-UD-042. Independent of UD-J-09.

## Merged Report UD-R-22: Stop the MuJoCo Regressor's Finite Difference From Clipping Small Inertias

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-22)

`compute_regressor` differentiates an exactly linear map with central differences and an absolute step of
`1e-6`. The prior finding recorded the wasted work. There is a correctness problem as well: when a principal
inertia is smaller than the step, the minus-side parameters are clipped to zero inertia, the difference is no
longer symmetric, and the inertia column is wrong.

### Evidence (UD-R-22)

`mujoco_regressor.py:220-221` and `:544-552`:

```python
    eigvals, eigvecs = np.linalg.eigh(I_c)
    eigvals = np.maximum(eigvals, 0.0)
```

```python
                    pi_minus = pi_orig.copy()
                    pi_minus[k] -= h_step
```

```python
                    Y_full[:, col] = (tau_plus - tau_minus) / (2.0 * h_step)
```

Reproduction (`../evidence/UD-R/repro_f042.py.txt`): one hinge about the body's own axis, angular acceleration
100 rad/s², so `∂τ/∂I_zz` is exactly 100.

```text
I_zz=1e-03: dtau/dI_zz = 100.0000 (exact 100.0000)  mj_inverse calls=23 mj_setConst calls=22
I_zz=2e-06: dtau/dI_zz = 100.0000 (exact 100.0000)  mj_inverse calls=23 mj_setConst calls=22
I_zz=5e-07: dtau/dI_zz = 75.0000 (exact 100.0000)  mj_inverse calls=23 mj_setConst calls=22
I_zz=1e-07: dtau/dI_zz = 55.0000 (exact 100.0000)  mj_inverse calls=23 mj_setConst calls=22
```

The values match the clipping explanation: `(I + h − 0)/(2h)` is 0.75 at `I = h/2` and 0.55 at `I = h/10`.

### Fix Specification (UD-R-22)

UD-J-08 has the full specification. The part that closes F-UD-042:

1. For body `b`, evaluate inverse dynamics once at a fixed valid reference (`m = 1`, `c = 0`, `I = identity`)
   and once per parameter at `reference + s·e_k` with `s = 0.25`; the column is `(τ_k − τ_ref)/s`. That is 11
   evaluations per body instead of 20.
2. Remove `h_step` (accept and ignore it for one release with a `DeprecationWarning`).
3. In `spatial_to_mujoco_parameters`, raise `ValueError` when an eigenvalue is below
   `-1e-12 * max(abs(eigenvalues))`; clip only round-off.
4. Keep restoring the model parameters in the `finally` block.

### Tests to Add (UD-R-22)

In `tests/unit/estimation/mosaic/test_mujoco_regressor.py`:

- `test_inertia_column_exact_for_light_body` — the hinge above with `I_zz` in `(1e-3, 5e-7, 1e-7)`; column value 100, `rel=1e-9`.
- `test_spatial_to_mujoco_rejects_negative_inertia` — `I_zz = -1e-6` raises `ValueError`.

### Acceptance Criteria (UD-R-22)

- [ ] `repro_f042.py` prints 100.0000 for every inertia.
- [ ] No absolute finite-difference step remains in `compute_regressor`.
- [ ] The existing eight tests pass (one needs UD-R-21 step 5).

## Reproduction Scripts

- [`run.sh.txt`](../evidence/UD-J/run.sh.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
