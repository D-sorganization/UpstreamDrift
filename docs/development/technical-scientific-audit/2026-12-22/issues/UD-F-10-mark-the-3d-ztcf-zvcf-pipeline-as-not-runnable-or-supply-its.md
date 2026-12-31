# UD-F-10: Mark the 3D ZTCF/ZVCF Pipeline as Not Runnable, or Supply Its Missing Parts

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-10`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | docs-vs-code                                                                    |
| Auditor Confidence       | Confirmed-By-Reading                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | S                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 2                                                                               |
| Depends On               | None                                                                            |
| Related                  | None                                                                            |
| Shares Files With        | `UD-F-05`, `UD-F-08`, `UD-F-11`                                                 |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/MATLAB_GOLF_MODEL_GUIDE.md`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/runZvcfSingleTime.m` (lines 81)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/model/mdl_reference/GolfSwing3D_Kinetic.mdl`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/scripts/MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR_3D.m` (lines 22-30)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/scripts/post_processing/postprocess_golf_simlog_enhanced.m` (lines 34)

## Problem

The 3D master script and `runZvcfSingleTime.m` present a 3D ZTCF/ZVCF pipeline, but:

- They load models `GolfSwing3D_KineticallyDriven` (line 38) and `GolfSwing3D_ZVCF` (line 230). Neither
  `.slx` exists in the repository; the only 3D model is `src/model/GolfSwing3D_Kinetic.slx`.
- The script changes into a project root and adds `Scripts/_BaseData Scripts`, `Scripts/_ZTCF Scripts`, …
  (the 2D tree layout, lines 22–30), loads `ModelInputs.mat` from that root (line 44; no `ModelInputs.mat`
  exists under `3D_Golf_Model/`), and calls `SCRIPT_UpdateCalcsforImpulseandWork_3D` (line 180) and
  `SCRIPT_TotalWorkandPowerCalculation_3D` (line 190); no file with either name exists.
- The ZVCF transfers 18 torque inputs and their positions. The model has 27 input channels. Missing: hip
  X and Y, spine X and Y, both forearm (LF/RF) channels and the three translation channels. The hip comment
  reads "Assuming Z is primary input axis".
- Positions carry `* 180/pi); % Example conversion` (line 358 and 17 more).

## Evidence

`runZvcfSingleTime.m:81`:

```matlab
    hipJointTorque = interp1(baseDataTable.Time, baseDataTable.HipTorqueZInput, simTime, 'linear', 'extrap'); % Assuming Z is primary input axis
```

`find src/engines/Simscape_Multibody_Models -name "GolfSwing3D_KineticallyDriven*" -o -name "GolfSwing3D_ZVCF*"`
returns nothing. The model snapshot lists `HipTorqueXInput`, `HipTorqueYInput`, `SpineTorqueXInput`,
`SpineTorqueYInput`, `LFTorqueInput`, `RFTorqueInput` (7, 7, 3, 3, 3, 3 occurrences in
`mdl_reference/GolfSwing3D_Kinetic.mdl`), none of which `runZvcfSingleTime.m` reads. The 18 names it does
read are `HipTorqueZInput`, `TorsoTorqueInput`, `LScap/RScapTorqueX/YInput`, `LS/RSTorqueX/Y/ZInput`,
`LE/RETorqueInput`, `LW/RWTorqueX/YInput`.

## Why It Is Wrong

Under SPEC §4 the control component is `M(q)⁻¹τ` with the _full_ applied torque vector at the _full_
configuration. Omitting nine of 27 channels and their coordinates gives neither. Because the models are
absent the code cannot be run to find this out.

## Impact

Readers and agents will take the 3D counterfactual capability as existing. Any future ZVCF model built to
fit this function would inherit the incomplete transfer.

## Fix Specification

1. Add a header block to the master script and `runZvcfSingleTime.m`: "NOT RUNNABLE in this repository —
   requires models `GolfSwing3D_KineticallyDriven.slx` and `GolfSwing3D_ZVCF.slx`, which are not checked
   in", and make both scripts `error(...)` at the top with that message when the models are not on the path.
2. Record the status in the calculation reference and in `MATLAB_GOLF_MODEL_GUIDE.md`.
3. If the pipeline is to be revived: derive the transfer list from `getPolynomialParameterInfo` (all 27
   channels), set every joint coordinate and zero every velocity, turn gravity off in the ZVCF model
   (as in the 2D model), and add the closure check of UD-F-02 step 4.
4. Delete `postprocess_golf_simlog_enhanced.m` and `postprocess_golf_simlog_rotmat.m` or fix them: both save
   `LH_ang_power`, `LH_ang_work`, … computed from a placeholder `omega = zeros(...)` / identity rotation
   log, and both compute hand-force power with the **clubhead** velocity (`dot(LH_force, CH_vel, 2)`),
   which is not the velocity of the point where the hand force acts.

## Tests to Add

- Python static test: every model name passed to `load_system`/`sim`/`Simulink.SimulationInput` in
  `3D_Golf_Model/matlab/src/scripts/*.m` has a matching `.slx` in the tree, or the script is on an explicit
  allow-list of "not runnable" scripts.

## Acceptance Criteria

- [ ] Running either script without the models fails immediately with the documented message.
- [ ] No result file is written from placeholder angular velocity.
- [ ] Guide states the 3D ZTCF/ZVCF status.

## Size and Dependencies

S for the status marking; L for a revival.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
