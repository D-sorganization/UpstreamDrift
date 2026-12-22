# UD-R-02: Convert Free-Joint Velocities Between MuJoCo and Pinocchio Conventions in `PinocchioWrapper`

| Field                    | Value                                                                             |
| ------------------------ | --------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-02`                                                                         |
| Severity                 | Medium                                                                            |
| Category                 | units                                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                              |
| Independent Verification | Confirmed by independent verifier                                                 |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review       |
| Suggested Issue Template | Physics                                                                           |
| Suggested Labels         | `physics`, `needs-triage`                                                         |
| Size                     | M                                                                                 |
| Suggested Assignee       | Low-level agent                                                                   |
| Wave                     | 2                                                                                 |
| Depends On               | None                                                                              |
| Related                  | None                                                                              |
| Shares Files With        | None                                                                              |
| Owner Decision Needed    | No                                                                                |
| Prior Coverage           | F-UD-003 (High) — **still present**, code unchanged; test gap F-UD-034 is UD-R-27 |
| Baseline Commit          | `06eb3654b6e3`                                                                    |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Re-run by the audit lead with a new free body at a random attitude and random velocity. MuJoCo reports 3.295 J; the wrapper returns 6.203 J, so the error can go either way. The inverse-dynamics output also differs from MuJoCo's bias force in every component. With the velocity, acceleration and force maps given in this issue, both agree with MuJoCo to 1e-14, so the proposed maps are right. **Severity lowered from High:** no module under `src/` imports the wrapper. It is documented public API, so the fix is still worthwhile.

## Locations

- `docs/user_guide/upstream_drift_user_manual/ch09_pinocchio_physics_engine.md`
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/pinocchio_interface.py` (lines 146-147)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/urdf_constants.py` (lines 14)
- `tests/unit/engines/mujoco/test_pinocchio_interface.py` (lines 120-134, 125-134)

## Problem

For a free joint MuJoCo stores `qvel = [v_lin in the WORLD frame, ω in the BODY frame]`. Pinocchio's
free-flyer joint expects `v = [v_lin in the BODY (local) frame, ω in the BODY frame]`. The wrapper converts
the quaternion ordering in `q` but copies `qvel` unchanged into every Pinocchio call. Whenever the floating
base is rotated relative to the world, kinetic energy, bias forces, inverse dynamics and forward dynamics are
computed for the wrong velocity. The same omission applies to accelerations and to the generalized-force and
mass-matrix outputs.

## Evidence

`pinocchio_interface.py:146-147` and `:552-557`:

```python
        q = self._mujoco_q_to_pinocchio_q(self.data.qpos)
        v = self.data.qvel.copy()
```

```python
        if v is None:
            v = self.data.qvel.copy()

        # Compute kinetic energy: KE = 0.5 * v^T * M * v
        m_matrix = self.compute_mass_matrix(q)
        ke = 0.5 * v.T @ m_matrix @ v
```

Reproduction (`../evidence/UD-R/repro_f003.py.txt`). One free body, mass 2 kg, COM at body `(0, 0.5, 0)` m, principal
inertia `(0.1, 0.2, 0.3)` kg·m², yawed 90° about world Z, `qvel = [1, 0, 0, 0, 0, 1]`. MuJoCo's own energy
(`mjENBL_ENERGY`) is the reference; the wrapper methods are the repository's, unmodified:

```
MuJoCo KE (mj energy)            : 1.400000 J
PinocchioWrapper.compute_kinetic : 0.400000 J   (rel err 71.4%)
Pinocchio KE with v_lin = R^T v  : 1.400000 J   (abs err ~1e-16)
wrapper rnea(a=0)   : [ 0.    1.   19.62  9.81  0.    0.  ]
rnea with mapped v  : [ 2.   -1.   19.62  9.81  0.   -1.  ]
```

Hand check of the reference: COM offset in the world is `R·(0, 0.5, 0) = (−0.5, 0, 0)`, so
`v_com = (1,0,0) + (0,0,1)×(−0.5,0,0) = (1, −0.5, 0)`; `KE = ½·2·1.25 + ½·0.3·1² = 1.25 + 0.15 = 1.40 J`.

Reachability (what was and was not shown): the wrapper builds its Pinocchio model by exporting URDF
(`_build_from_mjcf` calls `_build_from_urdf`, `:98-111`, `:130`); a free joint is exported as URDF type
`"floating"` (`mujoco_humanoid_golf/urdf_constants.py:14`), which Pinocchio parses as a free-flyer. In this audit environment
(MuJoCo 4.2, outside the repo's `mujoco>=3.6,<4.0` pin) that export path did not produce a usable model, so
the Pinocchio free-flyer model was built by hand and injected with `PinocchioWrapper.__new__`; the wrong
numbers come from the repository's `compute_kinetic_energy` / `compute_inverse_dynamics` bodies. No module
under `src/` imports `PinocchioWrapper`; it is public API described in
`docs/user_guide/upstream_drift_user_manual/ch09_pinocchio_physics_engine.md`. The only test uses a fixed-base
double pendulum at zero velocity (UD-R-27).

## Why It Is Wrong

MuJoCo documentation, "Floating objects": a free joint's `qvel` holds linear velocity in the global frame and
angular velocity in the local frame. Pinocchio `JointModelFreeFlyer`: the joint velocity is the spatial
velocity of the joint frame expressed in that frame (`[v_local; ω_local]`). With `R` the body-to-world
rotation from the free joint's quaternion, the maps are:

- velocity: `v_pin[0:3] = Rᵀ v_mj[0:3]`, `v_pin[3:6] = v_mj[3:6]`;
- acceleration: `a_pin[0:3] = Rᵀ a_mj[0:3] − ω × (Rᵀ v_mj[0:3])`, `a_pin[3:6] = a_mj[3:6]` (differentiate
  `v_local = Rᵀ v_world` with `d(Rᵀ)/dt = −[ω]× Rᵀ`, ω in the body frame);
- generalized force (power-conjugate): `τ_mj[0:3] = R τ_pin[0:3]`, `τ_mj[3:6] = τ_pin[3:6]`;
- mass matrix: `M_mj = Tᵀ M_pin T` with `T = blkdiag(Rᵀ, I₃, I_rest)`.

## Impact

Any floating-base model (every full-body golfer model) analysed through this wrapper gets wrong kinetic
energy, Coriolis/bias terms, inverse-dynamics torques and forward-dynamics accelerations, with no warning.
Error is zero only when the base is aligned with the world or its linear velocity is zero; 71 % in the
example above.

## Fix Specification

File: `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/pinocchio_interface.py`.

1. Add a private helper that returns, for every free joint, `(qpos_adr, dof_adr, R)`:
   iterate `i in range(self.model.njnt)`, keep `int(self.model.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_FREE)`,
   read `qadr = self.model.jnt_qposadr[i]`, `dadr = self.model.jnt_dofadr[i]`, build `R` from the MuJoCo
   quaternion `q_mj[qadr+3:qadr+7]` (w, x, y, z) with `mujoco.mju_quat2Mat` (reshape `(3, 3)`).
2. Add `_mujoco_v_to_pinocchio_v(self, q_mj, v_mj) -> np.ndarray` (copy, then
   `v[dadr:dadr+3] = R.T @ v_mj[dadr:dadr+3]`) and its inverse `_pinocchio_v_to_mujoco_v` (`R @ ...`).
3. Add `_mujoco_a_to_pinocchio_a(self, q_mj, v_mj, a_mj)` using the acceleration formula above, and the
   inverse (`a_mj_lin = R @ (a_pin_lin + ω × v_pin_lin)`).
4. Add `_pinocchio_tau_to_mujoco_tau(self, q_mj, tau_pin)` (`τ[dadr:dadr+3] = R @ τ_pin[dadr:dadr+3]`) and
   the inverse for torques passed _into_ forward dynamics.
5. Apply the maps at every call site: `sync_mujoco_to_pinocchio` (`:146-147`), `compute_inverse_dynamics`
   (`:296-300`; map `v`, `a` in and `τ` out), `compute_forward_dynamics` (`:336`; map `v`, `τ` in and `a`
   out), `compute_coriolis_matrix` (`:392`), `compute_dynamics_derivatives` (`:507`),
   `compute_kinetic_energy` (`:552-557`; use mapped `v` with the Pinocchio mass matrix), and return `Tᵀ M T`
   from `compute_mass_matrix` (`:343`) so the matrix is in MuJoCo coordinates like every other output. The
   Jacobian returned by `compute_end_effector_jacobian` (`:423`) must be right-multiplied by `T`; the Coriolis
   matrix and the derivative matrices must be transformed consistently (`Tᵀ · T`) or, if that is out of
   scope, those two methods must raise `NotImplementedError` for models with a free joint.
6. Keep the public signatures. Document in the class docstring that all inputs and outputs are in MuJoCo
   conventions and that the wrapper converts internally.
7. Models with ball joints: the same convention check is needed (MuJoCo ball-joint `qvel` is the angular
   velocity in the child body frame, as is Pinocchio's spherical joint, so no rotation is needed — assert this
   with a test rather than assume it). If a joint type is not covered by a test, raise
   `NotImplementedError` in `__init__` for that type instead of returning unverified numbers.
8. If the full mapping cannot be delivered in one PR, the minimum acceptable change is to raise
   `NotImplementedError("PinocchioWrapper does not support free joints yet")` in `__init__` when any joint is
   `mjJNT_FREE`. Do not leave the silent path.
9. Update `docs/user_guide/upstream_drift_user_manual/ch09_pinocchio_physics_engine.md` with the convention
   table.

## Tests to Add

`tests/unit/engines/mujoco/test_pinocchio_interface_free_joint.py` (skip when `pinocchio` is missing):

- Fixture: the single-free-body MJCF above with `model.opt.enableflags |= mjENBL_ENERGY`, pose yawed 90°,
  `qvel = [1, 0, 0, 0, 0, 1]`.
- `test_kinetic_energy_matches_mujoco` — `wrapper.compute_kinetic_energy()` equals `data.energy[1]` and the
  closed form `1.40 J`, `abs=1e-9`.
- `test_mass_matrix_matches_mujoco` — equals `mujoco.mj_fullM` output, `atol=1e-9`.
- `test_inverse_dynamics_matches_mujoco` — for a random `qacc`, `wrapper.compute_inverse_dynamics(a=qacc)`
  equals `data.qfrc_inverse` after `mujoco.mj_inverse`, `atol=1e-8`.
- `test_forward_dynamics_round_trip` — forward dynamics of that torque returns `qacc`, `atol=1e-8`.
- Parametrize over three base orientations (identity, 90° yaw, a random unit quaternion) and a two-body
  model (free base + one hinge).

## Acceptance Criteria

- [ ] `repro_f003.py` prints 1.400000 J for the wrapper.
- [ ] The four tests pass for all three orientations; they fail on the current code for the non-identity ones.
- [ ] No Pinocchio call in the file receives `self.data.qvel` or a caller-supplied `v` without the mapping.
- [ ] Manual chapter states the convention.

## Size and Dependencies

M (≈150 lines + ≈150 lines of tests). UD-R-27 is satisfied by the same PR.

## Merged Report UD-R-27: Test `PinocchioWrapper` Energy Against a Known Value

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-27)

The kinetic-energy test evaluates the wrapper at zero velocity and asserts that the result is a finite,
non-negative float. Zero satisfies it, and so does any implementation that returns a constant.

### Evidence (UD-R-27)

`test_pinocchio_interface.py:125-134`:

```python
        # Set state
        q = data.qpos.copy()
        v = data.qvel.copy()

        # Compute kinetic energy
        ke = wrapper.compute_kinetic_energy(q, v)

        assert isinstance(ke, float)
        assert ke >= 0.0
        assert np.isfinite(ke)
```

The fixture is a fixed-base double pendulum, so the module never exercises a free joint, where the wrapper is
wrong by 71 % (UD-R-02).

### Fix Specification (UD-R-27)

1. Set `v` to fixed non-zero values (for example `[1.5, -2.0]`) and compute the reference from MuJoCo:
   `mj_forward`, `mj_fullM`, then `0.5 * v @ M @ v`. Assert equality with `rel=1e-9`.
2. Do the same for the inverse-dynamics, mass-matrix and gravity tests in the module, which assert only shape and
   finiteness: compare with `mj_inverse`, `mj_fullM` and `qfrc_bias` at `qvel = 0`.
3. Add the free-joint cases specified in UD-R-02.

### Tests to Add (UD-R-27)

Those in the specification; no new file is needed.

### Acceptance Criteria (UD-R-27)

- [ ] No test in the module asserts only type, sign, shape or finiteness of a dynamics quantity.
- [ ] Multiplying the wrapper's kinetic energy by 1.01 makes the test fail (check once locally).

## Reproduction Scripts

- [`repro_f003.py.txt`](../evidence/UD-R/repro_f003.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
