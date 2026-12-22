# UD-F-09: Correct the 3D Hand Angular Power and Angular Impulse Function

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-09`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | scientific-accuracy                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Physics                                                                         |
| Suggested Labels         | `physics`, `needs-triage`                                                       |
| Size                     | S                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 2                                                                               |
| Depends On               | None                                                                            |
| Related                  | `UD-F-04`                                                                       |
| Shares Files With        | `UD-F-04`                                                                       |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/calculateWorkPowerAndAngularImpulse3D.m` (lines 115-120, 88-90)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/model/mdl_reference/GolfSwing3D_Kinetic.mdl`

## Problem

1. Left-hand and right-hand torque are both read from the _total_ hand torque, so
   `Total_Angular_Power = T_total·ω_L + T_total·ω_R` — about twice the true value when both hands hold one
   club.
2. The scalar elbow actuator torque is copied into X, Y and Z of a "vector".
3. `Total_Angular_Impulse` adds joint-axis actuator torques, joint-local torques and global torques of
   four different joints component by component.
4. The force columns it asks for (`CalculatedSignalsLogs_LHonClubForceGlobal_*`) do not exist in the model
   (the signal is `LHonClubFGlobal`), and the whole body sits in a `try/catch` that returns the input
   tables unchanged with a warning. On real data the function therefore does nothing.

It is currently called only from `tests/dataset_generator/test_enhanced_calculations.m`, hence Medium.

## Evidence

`calculateWorkPowerAndAngularImpulse3D.m:115-120`:

```matlab
    LH_Torque_ZTCF = ZTCFQ_updated{:, ["CalculatedSignalsLogs_TotalHandTorqueGlobal_1", ...
                                       "CalculatedSignalsLogs_TotalHandTorqueGlobal_2", ...
                                       "CalculatedSignalsLogs_TotalHandTorqueGlobal_3"]};
    RH_Torque_ZTCF = ZTCFQ_updated{:, ["CalculatedSignalsLogs_TotalHandTorqueGlobal_1", ...
                                       "CalculatedSignalsLogs_TotalHandTorqueGlobal_2", ...
                                       "CalculatedSignalsLogs_TotalHandTorqueGlobal_3"]};
```

`:130-132`:

```matlab
    LE_Applied_Torque_ZTCF = ZTCFQ_updated{:, ["LELogs_ActuatorTorque", ...
                                               "LELogs_ActuatorTorque", ...
                                               "LELogs_ActuatorTorque"]}; % Single value repeated
```

`:218-224`:

```matlab
catch ME
    warning('Error processing ZTCFQ data: %s', ME.message);
    % Return the original tables as is if columns are missing
    ZTCFQ_updated = ZTCFQ;
    DELTAQ_updated = DELTAQ;
    return;
end
```

`grep -c LHonClubForceGlobal mdl_reference/GolfSwing3D_Kinetic.mdl` → 0; `LHonClubFGlobal` → 11.

Numpy re-implementation (`../evidence/UD-F/repro_3d_formulas.py.txt`):

```
hand angular work: true 45.000 J | as coded 90.000 J | ratio 2.000
elbow angular impulse (N.m.s): true [0. 6. 0.] | as coded [6. 6. 6.] | norm ratio 1.732
```

## Why It Is Wrong

Total power of the two hand couples is `T_L·ω_L + T_R·ω_R`; with a rigid grip `ω_L = ω_R = ω_club`, so it
equals `T_total·ω_club` once. A hinge torque `τ` about unit axis `â` is the vector `τ·â(t)` in the global
frame, not `[τ, τ, τ]`. Angular impulse is a vector quantity about a stated point in one frame; vectors
resolved in different joint frames cannot be added.

## Impact

If wired into production as written it would silently no-op; if the column names were corrected it would
publish doubled hand angular work and a meaningless total angular impulse.

## Fix Specification

1. Read per-hand torques from the per-hand signals (in the model snapshot: `LWLogs` / `RWLogs`
   `…onClubTGlobal`; confirm exact names in `mdl_reference/GolfSwing3D_Kinetic.mdl`).
2. Fix the force column names to `LHonClubFGlobal` / `RHonClubFGlobal` under the group that logs them.
3. For the elbows, multiply the scalar actuator torque by the hinge axis expressed in the global frame
   (third column of the joint's logged rotation matrix, using the `I11…I33` columns).
4. Compute angular impulse per joint, in the global frame, and name the reference point. Remove the
   cross-joint sum, or define it as the impulse of external moments on a named body about its COM.
5. Replace the `try/catch` fallback with an explicit required-column check that raises and lists the
   missing names.
6. If the function has no production caller after UD-F-04 is resolved, delete it and its test instead.

## Tests to Add

- MATLAB: two hands, known per-hand couples, common `ω` → total work equals `∫(T_L+T_R)·ω`.
- MATLAB: missing column → error naming the column (not a warning).

## Acceptance Criteria

- [ ] No signal is read twice under two different names.
- [ ] No scalar is replicated into three components.
- [ ] Missing inputs raise.

## Size and Dependencies

S–M. Decide together with UD-F-04.

## Reproduction Scripts

- [`repro_3d_formulas.py.txt`](../evidence/UD-F/repro_3d_formulas.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
