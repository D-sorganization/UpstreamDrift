# UD-Q-02: Stop Serving a Gravity Holding Torque as "ZVCF" in the Drake, Pinocchio and MuJoCo Paths

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-02`                                                                                                            |
| Severity                 | High                                                                                                                 |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | M                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 1                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | `UD-Q-01`                                                                                                            |
| Shares Files With        | `UD-C-02`, `UD-C-08`, `UD-C-09`, `UD-D-07`                                                                           |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New.                                                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

On a Pinocchio sample arm, `zvcf_torque` equals g(q), ignores applied torque, and the recorder returns it for `zvcf_accel`. The Drake recorder does the same. Both GUIs show that key as "ZVCF (Applied Control)" in the Live Analysis tab. SPEC §4 and ADR-0062 define ZVCF as the control acceleration. On MuJoCo 3.6.0 the value was also 21–39 % below g(q) on a moving two-link model.

**Correction:** the separate Drake/Pinocchio "dual" plot does label the axis N·m. MuJoCo's single plot is worse than described: it applies `rad2deg` and labels the axis "Angle (deg)".

**Fix problems:** bare M⁻¹τ must not be called ZVCF on welded MuJoCo models (ADR-0062 D5). Missing series should return empty arrays, as now, not raise. The proposed sum test fails on damped models until ZTCF includes damping: on my MuJoCo model the sum missed the engine's acceleration by [5.3, −10.2] rad/s².

UD-D-07 covers the Drake/Pinocchio part of this defect.

## Locations

- `docs/help/drake_golf.md` (lines 38)
- `docs/help/pinocchio_golf.md` (lines 51, 72-75)
- `src/engines/physics_engines/drake/python/src/drake_analysis.py` (lines 133-136, 263-266, 99-136)
- `src/engines/physics_engines/drake/python/src/drake_gui_analysis.py` (lines 263-273)
- `src/engines/physics_engines/drake/python/src/drake_gui_viz.py` (lines 183-184)
- `src/engines/physics_engines/drake/python/src/drake_ui_mixin.py` (lines 346)
- `src/engines/physics_engines/mujoco/docker/src/humanoid_golf/iaa_helper.py` (lines 130-136)
- `src/engines/physics_engines/mujoco/python/humanoid_launcher.py` (lines 119-120)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/biomechanics.py` (lines 176-216)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/plotting_tab.py` (lines 35)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/visualization_tab.py` (lines 674)
- `src/engines/physics_engines/pinocchio/python/dtack/sim/dynamics.py` (lines 89-108, 92-95)
- `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui_ui_setup.py` (lines 237)
- `src/engines/physics_engines/pinocchio/python/pinocchio_golf/pinocchio_recorder.py` (lines 103-105)
- `src/shared/python/dashboard/widgets.py` (lines 154)
- `src/shared/python/plotting/renderers/comparison.py` (lines 84)
- `tests/unit/test_drake_gui_app.py` (lines 204-213)

## Problem

Five engine-side code paths still compute a quantity called ZVCF that is not the SPEC §4 control component. Three
of them (Pinocchio, Drake, MuJoCo) return a gravity holding torque, which is not an acceleration at all. The Drake
and Pinocchio help pages were rewritten to the SPEC wording, and a documentation test checks only that wording.

## Evidence

Pinocchio analyzer (`induced_acceleration.py:194-198`):

```python
        # ZVCF: Torque/Force if v=0.
        # M*a + G = tau.
        # If we define ZVCF as "Forces to hold static posture" => a=0, v=0 => tau = G.
        # This is computeGeneralizedGravity(q).
        zvcf_torque = pin.computeGeneralizedGravity(self.model, self._temp_data, q)
```

Drake analyzer (`drake_analysis.py:133-136`) and its recorder (`:263-266`):

```python
        tau_g = self.plant.CalcGravityGeneralizedForces(context)
        zvcf_torque = -tau_g

        return {"ztcf_accel": ztcf_accel, "zvcf_torque": zvcf_torque}
...
        if field_name == "zvcf_accel":
            # Drake computes zvcf_torque in example logic,
            # but let's assume we store accels if available
            return self.get_counterfactual_series("zvcf_torque")
```

The Pinocchio recorder does the same (`pinocchio_recorder.py:103-105`), with the comment "Assuming torque is stored
here for now or adapt". The shared dashboard labels that channel `"ZVCF (Applied Control)": "zvcf_accel"`
(`src/shared/python/dashboard/widgets.py:154`).

Help page (`docs/help/pinocchio_golf.md:72-75`):

```text
- Induced accelerations and ZTCF/ZVCF: repeated `pin.aba` evaluations at the
  same state; ZTCF zeros applied torque, while ZVCF evaluates the control
  acceleration with velocity and gravity terms zeroed, in
  `induced_acceleration.py`.
```

and `docs/help/pinocchio_golf.md:51`: "rad/s^2 (`ztcf_accel` drift and `zvcf_torque` control)".

MuJoCo analyzer (`biomechanics.py:202-207`) returns the same kind of torque, and gets it wrong while the model is
moving because it zeroes `qvel` without refreshing the velocity-dependent kinematics:

```python
            # ZVCF: Torque/Forces if v=0.
            self.data.qvel[:] = 0
            self.data.qacc[:] = 0
            res = np.zeros(self.model.nv)
            mujoco.mj_rne(self.model, self.data, 1, res)
            tau_zvcf = res.copy()  # This is g(q)
```

MuJoCo docker helper (`iaa_helper.py:130-136`) keeps control and gravity and zeroes only velocity
(`# a_zvcf = M^-1 * (tau_v0 - G)`), a further definition, stored as `zvcf_accel` by `humanoid_launcher.py:119-120`.

`dtack/sim/dynamics.py:92-95` calls the gravity-only step "canonical zero-velocity counterfactual dynamics".

Reproduction (`../evidence/UD-Q/repro_zvcf_torque.py.txt`, two-link Pinocchio model, `tau=(3.0,−1.0)`):

```text
analyzer 'zvcf_torque'          : [10.92918988  1.44952661]
g(q)  (holding torque, N m)     : [10.92918988  1.44952661]
SPEC s4 ZVCF = M^-1 tau (rad/s2): [  9.33345507 -26.99459074]
zvcf_torque == g(q)?            : True
zvcf_torque depends on tau?     : no - the method takes (q, v) only
```

Reproduction (`../evidence/UD-Q/repro_mujoco_zvcf_torque.py.txt`, canonical triple pendulum, `q̇=(2,−1,0.5)`):

```text
analyzer zvcf_torque [N m]      : [-47.86365449  -6.74970227  -1.43003721]
g(q) (bias at v=0) [N m]        : [-48.22775363  -7.69324218  -1.8607205 ]
zvcf_torque - g(q)              : [0.36409913 0.94353991 0.43068329]
SPEC s4 ZVCF M^-1 tau [rad/s^2] : [ 2.27026625  2.02558809 12.30197748]
mj_rne, qvel zeroed, stale cvel : [-47.86365449  -6.74970227  -1.43003721]
mj_rne after mj_fwdVelocity     : [-48.22775363  -7.69324218  -1.8607205 ] | equals g(q): True
```

The last two lines isolate the cause: calling `mj_fwdVelocity` after zeroing `qvel` recovers `g(q)` exactly.

Refutation attempt: the help text might describe a different code path. It names `induced_acceleration.py`, and the
only ZVCF-named output there is `zvcf_torque`. `compute_specific_control` in the same file does compute `M⁻¹τ`, but
it is not what the "Counterfactuals (ZTCF/ZVCF)" plot or the `zvcf_accel` series returns.

## Why It Is Wrong

The served quantity has the wrong units (N·m, documented as rad/s²) and does not depend on the applied torque
(documented as the control component). `ztcf_accel + zvcf` cannot equal the observed acceleration on these paths.
The MuJoCo value is also not the gravity torque its comment claims: it carries a velocity-dependent residue of
up to 12 % on joint 2 in the case above.

## Impact

A user who selects "ZVCF (Applied Control)" or "Counterfactuals (ZTCF/ZVCF)" in the Drake or Pinocchio GUI reads a
gravity holding torque plotted as a control acceleration. The MuJoCo GUI labels its torque "ZVCF (Zero Velocity)".
Cross-engine comparison of "ZVCF" between the shared dashboard path (correct) and these paths compares different
physical quantities.

## Fix Specification

1. `induced_acceleration.py`: change `compute_counterfactuals(q, v)` to `compute_counterfactuals(q, v, tau)`. Return
   `zvcf_accel = pin.aba(model, data, q, 0, tau) − pin.aba(model, data, q, 0, 0)` in rad/s². Return the gravity term
   under a new key `gravity_holding_torque` (N·m). Remove the key `zvcf_torque`.
2. `drake_analysis.py:99-136`: same change. Compute `zvcf_accel = M⁻¹τ` from the existing mass-matrix helper. Rename
   `zvcf_torque` to `gravity_holding_torque`.
3. `drake_analysis.py:263-266` and `pinocchio_recorder.py:103-105`: return the `zvcf_accel` series. If it was not
   recorded, raise the same unavailable error other missing series raise. Never return a torque series.
4. `drake_gui_analysis.py:263-273`, `drake_gui_viz.py:183-184`, `drake_ui_mixin.py:346`,
   `pinocchio_golf/gui_ui_setup.py:237`, `mujoco_humanoid_golf/gui/tabs/visualization_tab.py:674`,
   `mujoco_humanoid_golf/gui/tabs/plotting_tab.py:35` and `src/shared/python/plotting/renderers/comparison.py:84`:
   offer `ztcf_accel`, `zvcf_accel` and `gravity_holding_torque`, each with its unit on the axis label.
5. `mujoco_humanoid_golf/biomechanics.py:176-216`: compute `zvcf_accel` with `mj_solveM` on `qfrc_actuator +
qfrc_applied`. For `gravity_holding_torque`, call `mujoco.mj_fwdVelocity(model, data)` after zeroing `qvel` and
   before `mj_rne`, and restore the velocity-dependent fields in the `finally` block the same way.
6. `iaa_helper.py:130-136`: compute the control component as `qacc(v=0, ctrl) − qacc(v=0, ctrl=0)` and return it as
   `zvcf`. If the control-preserved value is still wanted, return it under `zero_velocity_control_preserved`.
7. `dtack/sim/dynamics.py:89-108`: rename `compute_zvcf` to `compute_zero_velocity_zero_torque_step`, keep a
   `DeprecationWarning` alias for one release, and delete the word "canonical".
8. Update `docs/help/drake_golf.md:38,53` and `docs/help/pinocchio_golf.md:51` to the new key names and units.
9. Update `tests/unit/test_drake_gui_app.py:204-213` to assert `zvcf_accel == M⁻¹τ` and
   `gravity_holding_torque == −τ_g`.

## Tests to Add

- Per engine (MuJoCo and Pinocchio with the real libraries, Drake in its engine lane): `ztcf_accel + zvcf_accel`
  equals forward dynamics at `(q, v, tau)` to 1e-9, and `zvcf_accel` changes when `tau` changes.
- MuJoCo: `gravity_holding_torque` at a state with non-zero velocity equals `qfrc_bias` evaluated at zero velocity.
- A recorder test: `get_time_series("zvcf_accel")` never returns the `gravity_holding_torque` array.
- Extend `test_ztcf_zvcf_documentation_contract.py` with an AST check that no engine module under
  `src/engines/physics_engines` defines a key or variable named `zvcf_torque`.

## Acceptance Criteria

- [ ] `grep -rn "zvcf_torque" src docs/help` returns nothing.
- [ ] The decomposition identity test passes for MuJoCo and Pinocchio in the default lane and for Drake in its lane.
- [ ] `../evidence/UD-Q/repro_zvcf_torque.py.txt` adapted to the new signature prints `zvcf_accel == M^-1 tau`.
- [ ] `../evidence/UD-Q/repro_mujoco_zvcf_torque.py.txt` prints a zero difference between the gravity torque and `g(q)`.

## Size and Dependencies

M. Independent of UD-Q-01, but land the two together so the docs change once.

---

## Reproduction Scripts

- [`repro_mujoco_zvcf_torque.py.txt`](../evidence/UD-Q/repro_mujoco_zvcf_torque.py.txt)
- [`repro_zvcf_torque.py.txt`](../evidence/UD-Q/repro_zvcf_torque.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
