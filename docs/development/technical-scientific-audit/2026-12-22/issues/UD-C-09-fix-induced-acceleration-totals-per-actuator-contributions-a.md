# UD-C-09: Fix Induced-Acceleration Totals, Per-Actuator Contributions and Their GUI Labels

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-09`                                                              |
| Severity                 | High                                                                   |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 1                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-02`, `UD-C-08`, `UD-Q-02`                                        |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Part (a) holds: on mujoco 3.6.0 and 3.17.0 the reported `total` differs from `qacc` by exactly `M⁻¹ qfrc_passive`. On a driven upper-body swing (3.6.0) that gap had norm 4,793 against a `qacc` norm of 104. Part (b) holds only when nu equals nv: the triple pendulum's shoulder motor was reported as `[0.55 -1.32 1.09]` against a true `[0.11 -0.26 0.22]`. **Correction:** the three golf models have nu ≠ nv, and there, selecting an actuator raises `ValueError` from `column_stack`, not a wrong number; no handler was seen in the per-frame analysis code. Part (c) confirmed by reading: the recompute path stores the total control curve under the typed name. **Fix spec note:** `actuator_moment` is stored sparse on both versions tried, so `actuator_moment[i]` must be densified first.

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/biomechanics.py` (lines 381-422)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/plotting_tab.py` (lines 313-364, 354)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/rigid_body_dynamics/induced_acceleration.py` (lines 48-131)

## Problem

(a) The decomposition stacks gravity, velocity, control and constraint right-hand sides but no
`qfrc_passive`, so the reported `total` differs from the simulated `qacc` whenever a joint has damping,
stiffness or a spring. (b) The "specific actuator" contribution builds a unit vector of length `nu`
(`tau_spec[act_id] = 1.0`) and passes it as an `nv`-length generalized torque: it is the response to
1 N·m on DOF index `act_id`, not the actuator's actual `gear·ctrl` on its own DOF, and has the wrong
length whenever `nu ≠ nv`. (c) The GUI then stores the **total** actuator contribution under the
user-typed actuator name.

## Evidence

`biomechanics.py:406-408`:

```python
                tau_spec = np.zeros(self.model.nu)
                tau_spec[act_id] = 1.0
                spec_comps = self.induced_analyzer.compute_components(tau_app=tau_spec)
```

`plotting_tab.py:354`: `res = analyzer.compute_induced_acceleration("actuator")`; `:364`:
`recorder.frames[i].induced_accelerations[spec_act] = val`.
`../evidence/UD-C/r03_batch.py.txt` P (damping 2.0, gear 50): `total` = `[50.23 -159.82]` vs `data.qacc` = `[31.69 -96.62]`;
difference `[-18.54 63.20]` equals `M⁻¹ qfrc_passive`. Selected actuator `a_wr`: reported
`[-3.429 13.227]`, true `M⁻¹τ_wr` = `[34.29 -132.27]` (factor −10 = `ctrl × gear`).

## Why It Is Wrong

`M q̈ = τ_act + τ_passive + τ_constraint − c(q,v) − g(q)`; omitting any term breaks
`Σ components = q̈`, the defining property of induced-acceleration analysis (Zajac & Gordon 1989;
Hamner et al. 2010). Refutation attempt: checked whether passive forces are folded into the velocity
term — they are not in joint space (`term_C` is `mj_rne` bias minus gravity).

## Impact

Per-actuator induced accelerations plotted in the GUI are wrong in magnitude and sign, and after the
recompute path all named actuators show the same curve (the total).

## Fix Specification

1. Add a `passive` column (`data.qfrc_passive`) and, if non-zero, an `applied` column
   (`data.qfrc_applied` + `xfrc_applied` mapped by `mj_xfrc`-equivalent) to `rhs_stack`; add a
   postcondition `‖Σ columns − data.qacc‖ < 1e-8` for contact-free states (warn with the residual otherwise).
2. Per-actuator contribution: `tau_i = actuator_moment[i]ᵀ * actuator_force[i]` (length `nv`), then
   `M⁻¹ tau_i` (or the constraint-consistent solve used for the other columns). Validate `tau_app.shape == (nv,)`.
3. `plotting_tab._recompute_induced_accelerations`: call the per-actuator method with `spec_act`
   resolved to an actuator id; raise a visible error for unknown names instead of plotting the total.

## Tests to Add

- `test_rigid_body_dynamics.py::test_induced_components_sum_to_qacc_with_damping`.
- `test_biomechanics.py::test_specific_actuator_induced_accel_equals_minv_gear_ctrl` (gear 50, `nu ≠ nv` fixture).
- GUI-free test of the recorder path: two actuators must yield different stored series.

## Acceptance Criteria

- [ ] Components sum to `qacc` (1e-8) on a damped, contact-free fixture.
- [ ] Per-actuator contributions sum to the `control` column.

## Size and Dependencies

M.

## Reproduction Scripts

- [`r03_batch.py.txt`](../evidence/UD-C/r03_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
