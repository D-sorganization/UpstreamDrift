# UD-H-09: Express the Club Path Gate's Continuity Limits as Physical Rates

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-09`                                                                                             |
| Severity                 | Medium                                                                                                |
| Category                 | numerical-method                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Physics                                                                                               |
| Suggested Labels         | `physics`, `needs-triage`                                                                             |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 2                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-R-23`                                                                                             |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/shared/python/motion_matching/club_only/path_impact_gate.py` (lines 154-156, 154-157, 29-31, 29-38)

## Problem

The path gate bounds the change of finite-difference velocity between consecutive frames at 8 m/s and
the change of angular speed at 80 rad/s. Both are "per frame", so the same smooth swing passes at one
sample rate and fails at another, a genuine discontinuity passes if the data are sampled finely enough,
and the real velocity drop at ball contact is counted as a path defect. The tolerances cannot be changed
(`__post_init__` rejects any other value).

## Evidence

`path_impact_gate.py:29-31`:

```python
    velocity_jump_m_s: float = 8.0  # per-frame change of finite-difference velocity
    rotation_jump_rad_s: float = 80.0  # per-frame change of angular speed
    impact_time_s: float = 0.0025  # about half a sample at the native 240 Hz clock
```

`path_impact_gate.py:154-156`:

```python
    vel = np.diff(pos, axis=0) / dt[:, None]
    omega = _angle(quat[:-1], quat[1:]) / dt
    vel_jump = float(np.max(np.linalg.norm(np.diff(vel, axis=0), axis=1)))
```

Reproduction (`../evidence/UD-H/t06_pathgate.py.txt`): a uniform circle (speed 50 m/s, radius 1.6 m; centripetal acceleration
`v²/R = 1562.5 m/s²`) and the two committed captures resampled by the repository loader:

```
analytic circle v=50 R=1.6 @    120 Hz: passed=False blockers=('velocity_jump',) velocity_jump=(12.947, 8.0, False) rotation_jump=(0.0, 80.0, True)
analytic circle v=50 R=1.6 @    240 Hz: passed=True blockers=() velocity_jump=(6.501, 8.0, True) rotation_jump=(0.0, 80.0, True)
analytic circle v=50 R=1.6 @    360 Hz: passed=True blockers=() velocity_jump=(4.338, 8.0, True) rotation_jump=(0.0, 80.0, True)
analytic circle v=50 R=1.6 @   1000 Hz: passed=True blockers=() velocity_jump=(1.562, 8.0, True) rotation_jump=(0.0, 80.0, True)
straight line with 6 m/s step in 1 ms @ 1000 Hz: passed=True blockers=() velocity_jump=(6.0, 8.0, True) rotation_jump=(0.0, 80.0, True)
Driver fixture clubhead (loader, 1000 Hz grid): passed=False blockers=('velocity_jump',) velocity_jump=(8.363, 8.0, False) rotation_jump=(13.781, 80.0, True)
Driver fixture clubhead (loader, 360 Hz grid): passed=False blockers=('velocity_jump',) velocity_jump=(10.753, 8.0, False) rotation_jump=(18.712, 80.0, True)
Driver fixture clubhead (loader, 240 Hz grid): passed=False blockers=('velocity_jump',) velocity_jump=(12.331, 8.0, False) rotation_jump=(20.095, 80.0, True)
Iron fixture clubhead (loader, 1000 Hz grid): passed=True blockers=() velocity_jump=(6.623, 8.0, True) rotation_jump=(15.95, 80.0, True)
Iron fixture clubhead (loader, 360 Hz grid): passed=False blockers=('velocity_jump',) velocity_jump=(8.408, 8.0, False) rotation_jump=(19.873, 80.0, True)
Iron fixture clubhead (loader, 240 Hz grid): passed=False blockers=('velocity_jump',) velocity_jump=(9.495, 8.0, False) rotation_jump=(14.092, 80.0, True)
```

## Why It Is Wrong

For a smooth path the per-frame velocity change is `a·Δt`; the gate therefore tests
`a < 8 m/s ÷ Δt`, which is 1920 m/s² at 240 Hz and 8000 m/s² at 1 kHz — a different physical limit at
each rate. A driver head at 50 m/s on a 1.6 m arc already needs 1562 m/s². At contact a driver head
loses several m/s within about half a millisecond (the fixture shows 50.8 → 46.1 → 38.7 m/s over two
360 Hz frames), which is physics, not a tracking error.

## Impact

The gate is not yet called from production code (only from
`tests/unit/motion_matching/club_only/test_path_impact_gate_15787.py`), so no shipped verdict is wrong
today. As written it would reject both measured captures at the 240 Hz rate its own comment calls native,
and accept or reject the same candidate depending on resampling.

## Fix Specification

1. Replace the two per-frame fields by rates: `max_acceleration_m_s2: float = 2500.0` and
   `max_angular_acceleration_rad_s2: float = 20000.0`. These starting values are placeholders with a
   stated basis (1.6 × the 1562 m/s² of the analytic driver arc; 80 rad/s per 4 ms frame); record in the
   docstring that they must be re-derived from the qualified captures before the gate is used for
   acceptance, and keep the "cannot be changed" guard.
2. Compute `acc = diff(vel) / (0.5 * (dt[:-1] + dt[1:]))` and compare `max‖acc‖`; same for angular speed.
3. Exclude the contact interval: mask samples with `|t − impact_time| ≤ contact_exclusion_s` (new fixed
   field, 0.004 s) from both continuity maxima, and report the excluded maxima separately in the result so
   they stay visible.
4. Rename the result keys (`velocity_jump_m_s` → `max_acceleration_m_s2`, …) and update the test file.
5. Do not simply raise the 8 m/s number.

## Tests to Add

`tests/unit/motion_matching/club_only/test_path_impact_gate_15787.py`:

- `test_verdict_is_rate_invariant_on_a_circle` — the analytic circle at 120, 240, 360 and 1000 Hz gives
  the same pass/fail and `max_acceleration_m_s2` within 2 % of 1562.5.
- `test_step_is_rejected_at_any_rate` — a 6 m/s step within one sample fails at 240 and 1000 Hz.
- `test_contact_deceleration_is_reported_not_blocking` — synthetic 10 m/s drop over 0.5 ms at impact passes
  continuity and appears in the excluded-interval report.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t06_pathgate.py.txt` gives one verdict per trajectory across all sample rates.
- [ ] No tolerance in `GateTolerances` is described as "per frame".

## Size and Dependencies

S–M. Independent; must land before the gate is wired into any acceptance path.

## Reproduction Scripts

- [`t06_pathgate.py.txt`](../evidence/UD-H/t06_pathgate.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
