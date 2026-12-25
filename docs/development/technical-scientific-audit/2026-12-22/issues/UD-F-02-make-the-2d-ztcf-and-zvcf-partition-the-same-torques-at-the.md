# UD-F-02: Make the 2D ZTCF and ZVCF Partition the Same Torques at the Same State

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-02`                                                                       |
| Severity                 | High                                                                            |
| Category                 | scientific-accuracy                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Confirmed by independent verifier                                               |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Physics                                                                         |
| Suggested Labels         | `physics`, `needs-triage`                                                       |
| Size                     | L                                                                               |
| Suggested Assignee       | Owner decision first, then low-level agent                                      |
| Wave                     | 1                                                                               |
| Depends On               | None                                                                            |
| Related                  | None                                                                            |
| Shares Files With        | `UD-F-15`                                                                       |
| Owner Decision Needed    | Yes — see Fix Specification                                                     |
| Prior Coverage           | none (MATLAB-side counterpart of F-UD-008 / F-UD-028)                           |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Unpacked the Simulink models and read the committed tables. The two scapula torque laws have no killswitch, so peak scapula torque is 268/192 N·m in BASE, ZTCF and ZVCF alike, while every other joint goes to zero in ZTCF. DELTA and ZVCF should agree at a fixed state but differ, as a vector norm relative to peak DELTA, by 31 % for total hand force and 176 % at the left shoulder. They agree at t = 0, where scapula torque is also zero. A model comment says the scapula was excluded on purpose, so this is an undocumented choice in the split rather than a slip. The sentence quoted from `SPEC.md` is a paraphrase; the real text says the sum matches total acceleration "under the declared split".

## Locations

- `SPEC.md` (lines 69-80)
- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/GolfSwing.slx`
- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/Scripts/SCRIPT_ZVCF_GENERATOR.m` (lines 6-9)

## Problem

SPEC §4 defines ZTCF as the drift component (applied torque zeroed) and ZVCF as the control component at
the same fixed state, summing exactly to the total. The 2D pipeline breaks this in two ways:

1. The kill switch that produces ZTCF does not act on the two scapula torques, so 268 N·m and 192 N·m stay
   applied in the "zero torque" run. The ZVCF then applies the full BASE scapula torques again. Scapula
   torque is in both components.
2. The club shaft is a flexible beam, but the ZVCF run sets only joint angles. It starts from an
   undeflected shaft, so it is not at the BASE configuration (clubhead up to 7.3 cm away).

As a result `BASE − ZTCF` (DELTA) and ZVCF disagree, although the generator's header says they add up.

## Evidence

Torque law inside `GolfSwing.slx` (unzipped, `chart_79.xml:27-30`; `chart_95.xml` is the right-side twin):

```matlab
function JointTorqueLScap = fcn(Time,LScapTimeGain,LScapConstant,LScapVelocity,LScapDamper,LScapPosition,LScapPositionGain,Killswitch,GlobalGain,KillDamp)

% Scapula Excluded Scapula Damper Excluded in Killswitch:
JointTorqueLScap=GlobalGain*(LScapTimeGain*Time+LScapConstant-LScapPositionGain*LScapPosition)-GlobalGain*LScapVelocity*LScapDamper;
```

Every other joint is gated, e.g. `chart_111.xml:28`:
`JointTorqueLShoulder = Killswitch*GlobalGain*(…)-GlobalGain*KillDamp*(…);`

`Scripts/SCRIPT_ZVCF_GENERATOR.m:6-9` (the claim):

```matlab
% be done with and without gravity on by changing the GolfSwingZVCF model
% solver settings. The reason for computing without gravity is that the
% ZVCF adds up to the Delta (the difference between the base swing and
% ZTCF) when gravity isn't counted twice.
```

The script then reads the scapula torques from BASE (`:110-111`,
`LScapJointTorque=interp1(BASE.Time,BASE.JointTorqueLScap,j,'linear');`) and applies them (`:133-134`).

Reproduction on the committed tables (`../evidence/UD-F/chk_delta_vs_zvcf2.py.txt`, `../evidence/UD-F/chk_delta_vs_zvcf.py.txt`, `../evidence/UD-F/chk_shaft.py.txt`):

```
scalar joint torques at the 29 ZVCF times: max|BASE|, max|ZTCF|, max|DELTA|, max|ZVCF|, max|DELTA-ZVCF|
  JointTorqueLShoulder      61.956     0.000    61.956    61.956     0.000
  JointTorqueLScap         268.441   268.438     0.003   268.441   268.438
  JointTorqueRScap         192.445   192.447     0.002   192.445   192.447
  JointTorqueHip           709.643     0.000   709.643   709.643     0.000

Check 2: DELTA(t_k) vs ZVCF(t_k) at the 29 sample times
  signal                 max|DELTA|   max|ZVCF|  max|DELTA-ZVCF|  rel(max)  RMS rel
  TotalHandForceGlobal       14.058      11.998            3.211     0.228    0.240
  LSonLArmFGlobal           279.680     484.415          420.380     1.503    1.638
  RSonRArmFGlobal           360.327     644.173          367.147     1.019    0.796
  LWonClubFGlobal           217.973     298.637          167.904     0.770    0.361
  LSonLArmTGlobal            43.810      43.809            0.001     0.000    0.000

butt-to-clubhead distance  BASE: min 1.1397 max 1.1420   ZVCF: min 1.1397 max 1.1397
clubhead position difference BASE vs ZVCF at same time (m): [0. 0.0375 0.0589 ... 0.0729 ... 0.0065]
```

At `t = 0` (zero velocity, undeflected shaft) DELTA and ZVCF agree exactly; the gap opens afterwards.

## Why It Is Wrong

At a fixed state `(q, q̇)`, joint reaction forces are affine in the applied torques:
`F = A(q)·q̈ + b(q, q̇, g) + B·τ` with `q̈ = M⁻¹(τ − c(q, q̇) − g(q))`. Therefore
`F_BASE − F_ZTCF = (A·M⁻¹ + B)(τ_BASE − τ_ZTCF)` and `F_ZVCF = (A·M⁻¹ + B)·τ_ZVCF`. They are equal only if
`τ_ZVCF = τ_BASE − τ_ZTCF` for **every** joint and both are evaluated at the same `q`. Here
`τ_BASE − τ_ZTCF ≈ 0` at the scapulae while `τ_ZVCF = 268 / 192 N·m`, and `q` differs in the shaft
deflection. SPEC.md:76-79 requires "sum equals total acceleration at the fixed state".

Refutation attempts: (i) a ZTCF row taken one step after the kill could explain a gap — ruled out, the
velocities agree to 1e-4 rad/s; (ii) gravity double counting — ruled out, the ZVCF model has gravity off.

## Impact

Every 2D ZVCF quantity (table `ZVCFTable`, `ZVCFTableQ`, the ZVCF and comparison plots) is not the
complement of the ZTCF. Statements of the form "the drift supplies X % and the control supplies Y %" built
from these tables do not close. The scapula exclusion is a deliberate model choice in the block comment,
but it is undocumented in the scripts and inconsistent with the ZVCF side.

## Fix Specification

1. Decide and document one definition (owner decision, see Open Questions): either (a) scapula torques are
   applied torques and are zeroed in ZTCF, or (b) they are passive (position-spring plus damper) and belong
   to the drift. Record it in the `manuals/upstreamdrift` calculation reference.
2. For (a): in `GolfSwing.slx` (and the `Nominal2D/` and `Model Output/Model and Parameters/` copies) switch
   both scapula blocks to the already-written "Included in Killswitch" line. For (b): in
   `SCRIPT_ZVCF_GENERATOR.m` set `JointTorqueLScap` and `JointTorqueRScap` to 0 in the ZVCF run
   (lines 133–134).
3. Shaft state: in `GolfSwingZVCF.slx`, replace the flexible shaft by a rigid body whose tip pose is set
   from the BASE table at each sample time, **or** log the beam's modal state in BASE and initialise it in
   the ZVCF with shaft stiffness forces excluded. Do not leave the shaft undeflected.
4. Add an executable closure check at the end of `SCRIPT_ZVCF_GENERATOR.m`: for
   `TotalHandForceGlobal`, `LSonLArmFGlobal`, `RSonRArmFGlobal`, compute
   `max|DELTA(t_k) − ZVCF(t_k)| / max|DELTA|` and `error(...)` above 1 %.
5. Fix the header comment to state the definition actually used.
6. Do not tune tolerances to make the check pass; if 1 % cannot be met, record measured residuals.

## Tests to Add

- Python test on the regenerated tables: the closure ratio above ≤ 0.01 for the three force signals.
- MATLAB test on a 2-link pendulum model: ZTCF + ZVCF accelerations equal BASE to 1e-8 at five states.

## Acceptance Criteria

- [ ] `max|JointTorque*| ` in the ZTCF table is 0 for every joint classified as "applied".
- [ ] `DELTA` vs `ZVCF` closure ≤ 1 % for the three force signals on regenerated tables.
- [ ] Clubhead position in ZVCF matches BASE to ≤ 1 mm at every sample time.
- [ ] The definition is written in the calculation reference and in the script header.

## Size and Dependencies

L (model edits in R2025b, regeneration, documentation). Needs the owner decision in step 1.

## Reproduction Scripts

- [`chk_delta_vs_zvcf.py.txt`](../evidence/UD-F/chk_delta_vs_zvcf.py.txt)
- [`chk_delta_vs_zvcf2.py.txt`](../evidence/UD-F/chk_delta_vs_zvcf2.py.txt)
- [`chk_shaft.py.txt`](../evidence/UD-F/chk_shaft.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
