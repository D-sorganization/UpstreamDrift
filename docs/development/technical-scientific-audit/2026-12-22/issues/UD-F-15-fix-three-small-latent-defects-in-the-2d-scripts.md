# UD-F-15: Fix Three Small Latent Defects in the 2D Scripts

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-15`                                                                       |
| Severity                 | Low                                                                             |
| Category                 | implementation-bug                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | S                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 3                                                                               |
| Depends On               | None                                                                            |
| Related                  | `UD-F-01`                                                                       |
| Shares Files With        | `UD-F-02`                                                                       |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/GolfSwing.slx`
- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/Scripts/SCRIPT_TotalWorkandPowerCalculation.m` (lines 94-143)

## Problem

1. Fractional work and power are element-wise ratios to the BASE total, which starts at 0 and changes sign
   during the swing. The columns contain NaN at the first row and spikes up to 4.6e4.
2. `SCRIPT_ZVCF_GENERATOR.m` zeroes a misspelled variable, `LShoudlerStartVelocity`. The model reads
   `LShoulderStartVelocity`. The left-shoulder start velocity is therefore never zeroed by the script; the
   ZVCF is correct today only because `ModelInputs.mat` already holds 0 for that parameter.
3. The clubhead drag block uses radius `2.5/39` m; 2.5 in is `2.5/39.37 = 0.0635` m, not 0.0641 m
   (area +1.9 %).

## Evidence

`SCRIPT_TotalWorkandPowerCalculation.m:94`:
`BASE.ZTCFLSFractionalWork=ZTCF.TotalLSWork./BASE.TotalLSWork;`

`../evidence/UD-F/chk_fractional.py.txt` on the committed BASE table:

```
ZTCFRSFractionalWork       nonfinite    1  max|finite|    5.027e+02  rows |f|>10:   33  final    1.4177  BASE total sign changes 2  min|BASE total| 0.00e+00
ZTCFRWFractionalWork       nonfinite    1  max|finite|    2.530e+04  rows |f|>10:  367  final    1.0560  BASE total sign changes 3  min|BASE total| 0.00e+00
DELTARWFractionalWork      nonfinite    1  max|finite|    4.614e+04  rows |f|>10:  417  final   -0.0522  BASE total sign changes 3  min|BASE total| 0.00e+00
```

`SCRIPT_ZVCF_GENERATOR.m:152`:
`assignin(mdlWks,'LShoudlerStartVelocity',Simulink.Parameter(0));`
The ZVCF model's joint block reads `LShoulderStartVelocity` (unzipped `GolfSwingZVCF.slx`,
`simulink/systems/system_467.xml:276`); decoded `ModelInputs.mat` gives `LShoulderStartVelocity = 0.0`
while `HipStartVelocity = -200` and `TorsoStartVelocity = -50` (`../evidence/UD-F/modelinputs.py.txt`).

Drag block: `FDrag = -1/2*1.225*3.1415927*(2.5/39)^2*0.47*u^2`.

## Why It Is Wrong

A ratio of two signed cumulative quantities is undefined where the denominator is zero and meaningless
near it. A parameter assignment to a name the model does not use has no effect. 1 in = 0.0254 m.

## Impact

Fraction plots show spikes that are numerical artefacts. A non-zero left-shoulder start velocity in the
inputs would silently give the ZVCF a moving left arm. Drag force is 1.9 % high (negligible against other
errors).

## Fix Specification

1. Fractions: compute only where `abs(BASE.Total…Work) > tol` (for example 1 % of its maximum absolute
   value) and store NaN elsewhere, or report fractions only at named events (impact, final time). Do not
   clip the spikes.
2. Line 152: correct the spelling to `LShoulderStartVelocity`. Then assert after the loop that every
   `*Velocity` joint column of `ZVCFTable` is exactly 0.
3. Drag block: use `(2.5*0.0254)` and name the constants (air density, sphere drag coefficient).
4. While in the model, document units and source for the parameters in `ModelInputs.mat` (segment masses
   5/5/25/20, lengths 12/14/15, `ShaftStiffness = 70`, `ClubheadMass = 0.25`): there is no provenance
   record in the tree.

## Tests to Add

- Python on regenerated tables: no fractional column has `|value| > 10`; first row NaN only where the
  denominator is below tolerance.
- MATLAB: ZVCF run with `LShoulderStartVelocity = 30` in the inputs still yields zero joint velocities.

## Acceptance Criteria

- [ ] No misspelled parameter name remains (`grep -c Shoudler` → 0 in scripts; the stale dictionary entry in the model is removed).
- [ ] Fraction columns are finite or NaN, never spikes.
- [ ] Parameter units and sources are written down.

## Size and Dependencies

S. Regenerate with UD-F-01.

## Reproduction Scripts

- [`chk_fractional.py.txt`](../evidence/UD-F/chk_fractional.py.txt)
- [`modelinputs.py.txt`](../evidence/UD-F/modelinputs.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
