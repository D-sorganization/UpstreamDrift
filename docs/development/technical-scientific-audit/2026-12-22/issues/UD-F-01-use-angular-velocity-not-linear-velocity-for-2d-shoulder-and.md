# UD-F-01: Use Angular Velocity, Not Linear Velocity, for 2D Shoulder and Elbow Angular Work

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-01`                                                                       |
| Severity                 | High                                                                            |
| Category                 | scientific-accuracy                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Confirmed by independent verifier                                               |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Physics                                                                         |
| Suggested Labels         | `physics`, `needs-triage`                                                       |
| Size                     | S                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 1                                                                               |
| Depends On               | `UD-F-02`, `UD-F-08`                                                            |
| Related                  | None                                                                            |
| Shares Files With        | `UD-F-08`                                                                       |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Recomputed from the committed `.mat` tables, deriving segment angular velocity from joint positions. The stored ZTCF and DELTA shoulder and elbow angular work equals the integral of torque times **linear** joint velocity to about 1e-14, so torque is multiplied by m/s. Final DELTA left-shoulder work is stored as 0 J; the geometric value is −43.8 J. ZTCF is stored as 9.2 J; it should be 0. Two corrections to the fix. First, `LeftElbowGlobalAV` is identical to `LeftShoulderGlobalAV`, so it is the upper arm, not the forearm, and a BASE = ZTCF + DELTA test would pass with the wrong body (right elbow: +43 J with the upper arm, −25 J with the forearm). Second, `matlab_optimized/core/processing/calculate_work_impulse.m` and its `_ORIGINAL` copy have the same defect.

## Locations

- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m`
- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/Scripts/SCRIPT_UpdateCalcsforImpulseandWork.m` (lines 78-81)

## Problem

The script that fills the ZTCF and DELTA work columns reads the "angular velocity" of the shoulders and
elbows from the **linear** velocity columns. Angular power is then `T · v` (N·m × m/s) instead of `T · ω`.
The result is integrated and stored as `LSAngularWorkonArm`, `RSAngularWorkonArm`,
`LEAngularWorkonForearm`, `REAngularWorkonForearm` and the matching power columns, which feed the
total-work, total-power and fractional-work columns. The wrists are correct.

## Evidence

`Scripts/SCRIPT_UpdateCalcsforImpulseandWork.m:77-83`:

```matlab
%Angular Velocities
LSAVTemp=ZTCF{i,["LSvGlobal"]};
RSAVTemp=ZTCF{i,["RSvGlobal"]};
LEAVTemp=ZTCF{i,["LEvGlobal"]};
REAVTemp=ZTCF{i,["REvGlobal"]};
LWAVTemp=ZTCF{i,["LeftWristGlobalAV"]};
RWAVTemp=ZTCF{i,["RightWristGlobalAV"]};
```

The same columns are read four lines earlier as linear velocities (`LSVTemp=ZTCF{i,["LSvGlobal"]};`, line 74).
The tables do contain `LeftShoulderGlobalAV`, `RightShoulderGlobalAV`, `LeftElbowGlobalAV`.

Reproduction on the committed tables (`../evidence/UD-F/chk_angular_work.py.txt`; work at the final time, joules):

```
=== ZTCF table (torques from ZTCF, velocities from ZTCF as in the script) ===
joint  stored final   int T.v_lin   int T.omega  stored==T.v?  stored==T.w?
LS           9.2046        9.2046        0.0000      8.88e-16      9.20e+00
LE          -1.2514       -1.2514        0.0000      5.55e-17      1.25e+00
LW           0.0000           nan        0.0000           nan      2.17e-17
=== DELTA table (torques from DELTA, velocities from ZTCF as in the script) ===
LS           0.0002        0.0002      -43.8100      1.75e-17      5.33e+01
LE           0.0001        0.0001       70.2910      4.87e-18      7.03e+01
LW          -3.2138           nan       -3.2138           nan      0.00e+00
=== BASE table (work columns come from the Simulink model, not the script) ===
LS    stored final   -43.8156   int T.v_lin     9.2048   int T.omega   -43.8100
LE    stored final    70.2961   int T.v_lin    -1.2514   int T.omega    70.2910
additivity of angular work at final time: BASE vs ZTCF+DELTA (stored columns)
  LS: BASE  -43.8156   ZTCF+DELTA    9.2048
  LE: BASE   70.2961   ZTCF+DELTA   -1.2514
```

The stored ZTCF/DELTA columns equal `∫T·v` to machine precision. The correct values are 0 J (ZTCF) and
−43.81 J / +70.29 J (DELTA).

Effect on the total-work columns (`../evidence/UD-F/chk_total_work_fraction.py.txt`; "fixed" swaps only the angular term for `∫T·ω`):

```
final-time values, joules
joint  BASE total  ZTCF stored  DELTA stored  sum stored |  ZTCF fixed  DELTA fixed  sum fixed | frac ZTCF stored -> fixed
LS       462.6440     451.1995       65.8260    517.0255 |    441.9949      22.0157   464.0106 |   0.9753 ->   0.9554
      stored fractional columns at final time: ZTCF 0.9753  DELTA 0.1423  (sum 1.1175)
LE       445.7469     410.1330      -34.8715    375.2616 |    411.3845      35.4195   446.8040 |   0.9201 ->   0.9229
      stored fractional columns at final time: ZTCF 0.9201  DELTA -0.0782  (sum 0.8419)
```

With the stored columns, ZTCF + DELTA misses the BASE total by +54 J (left shoulder) and −70 J (left
elbow). With `ω`, both close to within 1.4 J.

## Why It Is Wrong

Power delivered by a couple `T` to a rigid body is `P = T · ω`, with `ω` the body's angular velocity
(rad/s). `T · v` has units N·m·m/s and is not a power. Physically, the ZTCF joint torque about the hinge
axis is zero, and the remaining constraint torque is perpendicular to `ω`, so ZTCF angular work must be 0;
all of the BASE angular work belongs to DELTA. The 3D port already uses the right columns
(`3D_Golf_Model/matlab/src/functions/calculateWorkAndImpulse3D.m:86-89`, `LSAVGlobal*`, `LEAVGlobal*`), so
the two implementations disagree.

Refutation attempt: I checked whether `LSvGlobal` might secretly hold angular velocity. It does not — its
y and z components are equal (the 45° swing plane), while `LeftShoulderGlobalAV` is the plane normal
`[0, 3.09, −3.09]`.

## Impact

The stored left-shoulder DELTA total work is 65.8 J where the consistent value is 22.0 J, and the stored
left-elbow DELTA total work is −34.9 J where the consistent value is +35.4 J (wrong sign). The published
work fractions for a joint do not sum to 1 (1.12 and 0.84).

Every 2D output that uses shoulder/elbow ZTCF or DELTA angular work or power is wrong, with no warning:
`TotalLSWork`, `TotalRSWork`, `TotalLEWork`, `TotalREWork`, the matching power columns, and the
`ZTCF*FractionalWork/Power` and `DELTA*FractionalWork/Power` columns for those four joints, plus every plot
built from them. The committed `Tables/ZTCF.mat`, `DELTA.mat`, `ZTCFQ.mat`, `DELTAQ.mat` carry the wrong
values. `BASE ≠ ZTCF + DELTA` for these columns (−43.8 vs +9.2 J).

Rated High rather than Critical because the 2D MATLAB pipeline is not on the application's default Python
path; inside that pipeline it is the default path and nothing warns.

## Fix Specification

1. In **both** copies of `SCRIPT_UpdateCalcsforImpulseandWork.m`, at lines 78–81 and 376–379, replace the
   four column names:
   `"LSvGlobal"`→`"LeftShoulderGlobalAV"`, `"RSvGlobal"`→`"RightShoulderGlobalAV"`,
   `"LEvGlobal"`→`"LeftElbowGlobalAV"`, and for the right elbow use the right-elbow angular-velocity column.
2. Before step 1, list the table variables and confirm the right-elbow column name. The committed tables
   expose `LeftElbowGlobalAV` but I found no `RightElbowGlobalAV`; a column named `RightShoulderGlobalAV`
   appears inside the right-elbow log group. If the right-elbow angular velocity is not logged, add the
   signal to the model's RE log bus in R2025b rather than substituting another body's `ω`.
3. Do **not** change lines 72–75 / 370–373 (the linear velocities used for linear power are correct).
4. Regenerate `Tables/*.mat` from a fresh R2025b run of `MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m` and
   commit the regenerated tables and figures in the same change.
5. Record the correction in the calculation reference under `manuals/upstreamdrift` (work/power section),
   stating that earlier 2D shoulder/elbow ZTCF/DELTA angular-work values were invalid.

Do not "fix" this by editing the committed `.mat` tables by hand.

## Tests to Add

- Python test `tests/engines/simscape/test_2d_tables_energy_consistency.py` (no MATLAB needed): load
  `Tables/BASE.mat`, `ZTCF.mat`, `DELTA.mat`; for LS/RS/LE/RE/LW/RW assert
  `|BASE.<J>AngularWork − (ZTCF + DELTA)| ≤ 0.5 J` at the final time and that each stored column equals
  `S*cumtrapz(T·ω)` within 1e-6. This test fails today (−43.8 vs +9.2 J).
- MATLAB unit test with a synthetic single-hinge table (constant torque about the hinge axis, known `ω`):
  expected angular work `τ·Δθ`.

## Acceptance Criteria

- [ ] No `*vGlobal` column is used as an angular velocity in either copy of the script.
- [ ] Regenerated tables satisfy `BASE = ZTCF + DELTA` for all six angular-work columns within 0.5 J.
- [ ] ZTCF shoulder/elbow angular work is 0 within 1e-6 J for the nominal inputs.
- [ ] The Python consistency test passes in CI.

## Size and Dependencies

S for the code change; M including the R2025b regeneration. Step 4 depends on UD-F-02 and UD-F-08 if those
are fixed in the same regeneration.

## Reproduction Scripts

- [`chk_angular_work.py.txt`](../evidence/UD-F/chk_angular_work.py.txt)
- [`chk_total_work_fraction.py.txt`](../evidence/UD-F/chk_total_work_fraction.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
