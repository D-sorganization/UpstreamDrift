# UD-C-11: Make the ZVCF Control Component Consistent Across `counterfactuals.py` and `drift_control.py`

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-11`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | `UD-C-04`                                                              |
| Shares Files With        | `UD-C-04`                                                              |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | referenced in code as issues #14495, #14943, #16729                    |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/counterfactuals.py` (lines 306-315, 310-315)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/drift_control.py` (lines 145-164, 238-239)

## Problem

`CounterfactualAnalyzer._control_acceleration` evaluates the actuator model at **zero velocity**
(`data.qvel[:] = 0` before `mj_forward`), while `DriftControlDecomposer._compute_control_acceleration`
evaluates `qfrc_actuator` at the **observed** `(q, v)`. For any actuator whose force depends on
velocity (MuJoCo `position` with `kv`, `velocity`, `damper`, muscles) the two "control components"
differ, and the counterfactual one no longer satisfies the documented identity `ztcf + zvcf = observed`.
Also, `DriftControlDecomposer.decompose` documents `Raises: ValueError: If superposition fails` but only
logs a warning, and its gravity/velocity breakdown of the drift omits the passive term.

## Evidence

`counterfactuals.py:310-315`:

```python
        data.qpos[:] = qpos
        data.qvel[:] = 0
        data.ctrl[:] = ctrl
        mujoco.mj_forward(self.model, data)
        mass = full_mass_matrix(mujoco, self.model, data)
        return np.linalg.solve(mass, data.qfrc_actuator)
```

`zvcf` docstring (`:317-356`): "so `ztcf + zvcf` is the observed acceleration with gravity counted once".
`drift_control.py:238-239`: `Raises:` / `ValueError: If superposition fails (residual > 1e-5)`; `:207`: `logger.warning(`.
`../evidence/UD-C/r02_batch.py.txt` B (position actuators `kp=50 kv=5`): observed `[-148.32 529.72]`; `ztcf + zvcf` =
`[-101.96 371.72]`; control component: `DriftControlDecomposer` `[-140.13 505.82]` vs
`CounterfactualAnalyzer.zvcf` `[-93.77 347.83]`; the `DriftControlDecomposer` residual is `1.1e-13`, and the
counterfactual residual is round-off by construction (UD-C-04), so neither flags the disagreement.

## Why It Is Wrong

SPEC §4: ZVCF is `M(q)⁻¹ τ` where τ is "the declared applied torque" at the fixed achieved state; zeroing
"velocity and gravity terms" refers to the plant's bias terms, not to re-evaluating the actuator law at
a different state. With τ re-evaluated at `v = 0`, "their sum matches total acceleration at the same
fixed state" fails. Refutation attempt: for pure `motor` actuators the two agree (verified in r02-A), so
the defect is limited to state-dependent actuators — which include every MyoSuite muscle and any servo.

## Impact

Two public APIs return different numbers under the same name for servo- or muscle-actuated models, and
neither flags it (see UD-C-04).

## Fix Specification

1. `_control_acceleration`: evaluate `qfrc_actuator` at the observed `(q, v, ctrl)` on scratch data, then
   solve with `M(q)`; do not zero `qvel` before `mj_forward`. Take `qvel` as a parameter.
2. Factor the shared computation into one function (e.g. `engine_core.mujoco_compat.control_acceleration`)
   used by both classes; delete the duplicate.
3. `DriftControlDecomposer.decompose`: either raise `ValueError` as documented when the residual exceeds
   tolerance on a contact-free state, or change the docstring to "logs a warning"; add
   `drift_passive_component = M⁻¹ qfrc_passive` so `gravity + velocity + passive = drift`.
4. For state-dependent actuators, record in the result which actuator state was used.

## Tests to Add

- `test_counterfactuals.py::test_zvcf_plus_ztcf_equals_observed_for_position_velocity_servo`.
- `test_drift_control.py::test_control_component_matches_counterfactual_zvcf` (parametrised over motor,
  position-with-kv, velocity actuators).
- `test_drift_control.py::test_drift_breakdown_sums_to_drift_with_damping`.

## Acceptance Criteria

- [ ] Both classes return identical control components for all actuator types in the parametrised test.
- [ ] `ztcf + zvcf == observed` (1e-9) on contact-free fixtures with velocity-dependent actuators.
- [ ] Docstring and behaviour of `decompose` agree.

## Size and Dependencies

M. With UD-C-04.

## Reproduction Scripts

- [`r02_batch.py.txt`](../evidence/UD-C/r02_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
