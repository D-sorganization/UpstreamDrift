# UD-D-10: Conformance FK Check Uses a 5 mm Tolerance on an Untyped Flattened Pose Vector; Torque RMS Check Is Asymmetric

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-10`                                                                                                    |
| Severity                 | Low                                                                                                          |
| Category                 | validation-gap                                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 3                                                                                                            |
| Depends On               | None                                                                                                         |
| Related                  | `UD-D-08`                                                                                                    |
| Shares Files With        | `UD-D-11`                                                                                                    |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | README (2026-10-16) mentions the 5 mm gate as skip-prone, not its looseness.                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `src/config/parity_tolerances.yaml` (lines 10-11)
- `src/config/parity_tolerances_loader.py`
- `src/shared/python/engine_core/cross_engine_validator.py` (lines 231-242)

## Problem

1. The FK conformance check compares poses with the `"end_effector"` tolerance of 5e-3 after concatenating every
   array in the pose map into one vector. Whatever a pose contains (position, quaternion, rotation matrix) is
   compared against the same absolute 5e-3; for a unit-quaternion component that is roughly 0.6° and for a rotation
   matrix entry about 0.3°. The registered model-to-model tolerance for prescribed kinematics is 0.1 mm.
2. `compare_torques_with_rms` normalises the RMS difference by the RMS of `engine1_torques` only, with a 10 %
   default threshold. The verdict depends on argument order.

## Evidence

```python
238:         "end_effector": 5e-3,  # meters; v1 parity spec target
...
326:         expected = _flatten_pose_map(reference.fk_poses)
327:         actual = _flatten_pose_map(actual_poses)
...
333:             metric="end_effector",
```

```python
941:             values.append(np.asarray(pose[body_name], dtype=float).reshape(-1))
```

```python
716:         rms_diff = np.sqrt(np.vdot(diff, diff) / diff.size)
717:         rms_mag = np.sqrt(
718:             np.vdot(engine1_torques, engine1_torques) / engine1_torques.size
719:         )
...
726:         passed = rms_pct < rms_threshold_pct
```

`parity_tolerances.yaml:10-11`: `landmark_error_mm:` / `max: 0.1`.

Worked example for item 2 (arithmetic, not a run): torques `1.000` vs `1.105` give 10.5 % (fail) in one order and
`0.105 / 1.105 = 9.5 %` (pass) in the other.

## Why It Is Wrong

Two rigid-body engines given the same model and `q` agree on FK to round-off (this audit measured exact Jacobian
agreement and 1e-15 dynamics agreement). A 5 mm gate — 50× the registered 0.1 mm bound — cannot detect a wrong
joint offset below 5 mm or a wrong axis by a fraction of a degree. A symmetric comparison must not change verdict
under argument swap.

## Impact

Low today because the harness runs only on a mock (UD-D-08). Once real adapters are wired, the FK check would pass
frame or offset errors that the registered tolerance is meant to catch.

## Fix Specification

1. In `validate_forward_kinematics`, require each pose entry to be a mapping with explicit `position_m` (3,) and,
   optionally, `quaternion_wxyz` (4,); reject bare arrays with a `ValueError`.
2. Compare positions with the registered bound loaded through `src/config/parity_tolerances_loader.py`
   (`prescribed_kinematics.landmark_error_mm`), and orientations as a geodesic angle against the registered
   `angular_error_mrad` bound. Remove `"end_effector": 5e-3` from `TOLERANCES`; if a 5 mm figure must remain for
   the Simscape trajectory RMSE gate, name it `grip_rmse_vs_simscape_m` and do not use it for FK.
3. In `compare_torques_with_rms`, add a required keyword `reference: Literal["engine1", "engine2", "symmetric"]`;
   `"symmetric"` normalises by `max(rms(engine1), rms(engine2))`. Default to `"symmetric"`.
4. No `Tolerance-Change-Evidence` trailer is needed: this change tightens a tolerance, it does not loosen one.

## Tests to Add

- Engine-free: mock FK offset of 1 mm fails; 0.05 mm passes; 2 mrad rotation fails per the registered bound.
- `compare_torques_with_rms(a, b, reference="symmetric") == compare_torques_with_rms(b, a, reference="symmetric")`
  for the worked example above.

## Acceptance Criteria

- [ ] FK check tolerance is read from `parity_tolerances.yaml`, not a literal.
- [ ] Position and orientation are compared in their own units.
- [ ] Torque RMS verdict is invariant under argument swap in symmetric mode.

## Size and Dependencies

S. Best landed with UD-D-08.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
