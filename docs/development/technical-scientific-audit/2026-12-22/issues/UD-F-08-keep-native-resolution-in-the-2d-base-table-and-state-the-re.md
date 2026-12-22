# UD-F-08: Keep Native Resolution in the 2D BASE Table and State the Real Sampling of ZTCF/DELTA

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-08`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | numerical-method                                                                |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Physics                                                                         |
| Suggested Labels         | `physics`, `needs-triage`                                                       |
| Size                     | M                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 1                                                                               |
| Depends On               | None                                                                            |
| Related                  | `UD-F-01`, `UD-F-02`                                                            |
| Shares Files With        | `UD-F-01`, `UD-F-10`                                                            |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none                                                                            |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m` (lines 154, 154-164)
- `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/Scripts/extract_ztcf_row.m`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/scripts/MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR_3D.m` (lines 80)

## Problem

The ZTCF is sampled at 29 instants, 10 ms apart. The script then resamples the BASE run **to those same 29
instants** and builds the 0.1 ms BASE, ZTCF and DELTA tables by cubic spline through the 29 points. The
full-resolution BASE simulation is thrown away. The 2,801-row tables look like 0.1 ms data but contain
29 samples of information, and all work and impulse integrals are trapezoid sums of that spline with a
hard-coded step `S = 0.0001`.

## Evidence

`MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m:154-164`:

```matlab
BaseDataMatched=retime(BaseDataTimetable,ZTCFTime,'spline');

%Generate the Delta:
DELTATimetable=BaseDataMatched-ZTCFTimetable;

%Define sample time of new table
Ts=0.0001;

BASEUniform=retime(BaseDataMatched,'regular','spline','TimeStep',seconds(Ts));
ZTCFUniform=retime(ZTCFTimetable,'regular','spline','TimeStep',seconds(Ts));
DELTAUniform=retime(DELTATimetable,'regular','spline','TimeStep',seconds(Ts));
```

Reproduction on the committed tables (`../evidence/UD-F/chk_spline.py.txt`): rebuild every numeric column from its own values
at the 29 knots with a not-a-knot cubic spline and compare with the stored 2,801 rows.

```
rows 2801 dt 0.0001 knots 29 knot times [0.   0.01 0.02] ... 0.28
BASE: 476 numeric columns tested; worst relative deviation from 29-knot not-a-knot spline = 5.46e-14
ZTCF: 476 numeric columns tested; worst relative deviation from 29-knot not-a-knot spline = 5.88e-14
d/dt(MPx) vs MPvx: max abs diff 0.0810 m/s at t=0.0000;  max|v| 9.510;  rel 0.852%
d/dt(RWx) vs RWvx: max abs diff 0.2076 m/s at t=0.0000;  max|v| 10.907;  rel 1.903%
```

## Why It Is Wrong

Resampling BASE from 29 points adds interpolation error to a signal that was available at solver
resolution (`MaxStep = 0.001`). For ZTCF and DELTA the 10 ms sampling is the true resolution and a 0.1 ms
table overstates it. The internal inconsistency between splined position and splined velocity (0.9–1.9 %)
is a lower bound on the interpolation error for smooth signals; faster signals near release will be worse.
`S = 0.0001` is correct only while `Ts` on line 160 stays 0.0001; the two are not linked.

Related fragilities in the same path: the loop bound `for i=0:28` and `StopTime = 0.28` are hard-coded, so
a swing of different duration is silently truncated; `extract_ztcf_row.m:18` selects the row with
`find(data.KillswitchState == 0, 1)` (exact floating-point comparison) and returns an empty row if the
value is not exactly 0.

## Impact

BASE values, peaks and integrals carry an avoidable interpolation error of order 1 %. Readers of the tables
cannot tell that ZTCF/DELTA are 10 ms data. A change of `Ts` would silently scale every work and impulse.

## Fix Specification

1. Build `BASEUniform` from `BaseDataTimetable` (native), not from `BaseDataMatched`:
   `BASEUniform=retime(BaseDataTimetable,'regular','spline','TimeStep',seconds(Ts));`.
2. Keep `BaseDataMatched` only for forming DELTA at the 29 knots.
3. Replace `S*cumtrapz(X)` by `cumtrapz(<table>.Time, X)` throughout
   `SCRIPT_UpdateCalcsforImpulseandWork.m` and delete `S`.
4. Store the ZTCF sample times in the saved tables (`ZTCF.Properties.UserData.sample_times`) and state the
   10 ms sampling in the table description and in figure captions.
5. Replace `for i=0:28` / `j=i/100` with a vector derived from the BASE stop time and a named
   `ztcf_dt = 0.01`; apply the same vector in `SCRIPT_ZVCF_GENERATOR.m:97`.
6. In `extract_ztcf_row.m` use `find(data.KillswitchState < 0.5, 1)` and `error(...)` when no row is found.
7. Run a one-off convergence check in R2025b with `ztcf_dt = 0.005` and record the change in the headline
   DELTA work values in the calculation reference.

Do not raise the spline density further; that does not add information.

## Tests to Add

- Python test on regenerated tables: BASE at 0.1 ms must **not** be reproducible from its 10 ms knots to
  1e-10 (proves native data was kept), while `DELTA(t_k) = BASE(t_k) − ZTCF(t_k)` holds at the knots.
- MATLAB test: `cumtrapz(time, …)` result is invariant to a change of `Ts`.

## Acceptance Criteria

- [ ] BASE table derives from the native simulation output.
- [ ] No hard-coded `S`, `28`, or `/100` remains in the three scripts.
- [ ] Sampling of ZTCF/DELTA is recorded in the saved tables.

## Size and Dependencies

M. Regenerate tables together with UD-F-01 and UD-F-02.

## Reproduction Scripts

- [`chk_spline.py.txt`](../evidence/UD-F/chk_spline.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
