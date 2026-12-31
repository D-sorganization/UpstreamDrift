# UD-L-12: Convert Roll Slip to a Surface Speed Before Combining It With Axial Slip

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-12`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | units                                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | None                                                                                                      |
| Shares Files With        | `UD-L-21`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/club_fitting/grip_motion.py`
- `src/shared/python/grip_contact/grip_margin_swing.py` (lines 140-145)
- `src/shared/python/grip_contact/topology_contact.py` (lines 989)

## Problem

`pad_tangential_speed_m_s` forms `hypot(|d(roll)/dt|, |d(axial)/dt|)` with roll in radians and axial slip in
metres, and the result is compared with a 0.001 m/s slip threshold. The roll term is an angular rate, about 79 times
larger numerically than the surface speed it represents (1/r with r = 0.0127 m).

## Evidence

`grip_margin_swing.py:140-145`:

```python
        roll = np.asarray(run.roll_slip_rad[side], float)
        axial = np.asarray(run.axial_slip_m[side], float)
        rate = np.hypot(
            np.abs(np.gradient(roll, time_s)),
            np.abs(np.gradient(axial, time_s)),
        )
```

Reproduction (`../evidence/UD-L/slip_units.py.txt`): 0.02 rad/s roll, no axial slip.

```python
t = np.linspace(0.0, 0.04, 41)
run = NS(series=NS(time_s=t), roll_slip_rad={"L": 0.02*t, "R": 0*t}, axial_slip_m={"L": 0*t, "R": 0*t})
speed = pad_tangential_speed_m_s(run, {}, NS(physical_grip_pairs=lambda role: [0]))
print(speed.max(axis=0), GRIP_RADIUS_M*0.02, slip_events(speed, 0.001, DEFAULT_SLIP_SPEED_M_S))
```

Actual output:

```text
reported pad 'speed' [m/s] : 0.02          true surface slip r*omega: 0.000254 m/s (r = 0.0127 m)
threshold: 0.001 m/s      slip_events(reported): (1, 0.041 s)      slip_events(r*omega): (0, 0.0)
```

## Why It Is Wrong

Surface slip speed from roll is `r·ω`. Adding rad/s to m/s in quadrature is dimensionally inconsistent; the function
name and the threshold are both in m/s.

## Impact

Slip events and slip durations in `GripMarginReport` are over-counted for any roll motion above 0.001 rad/s
(0.06 °/s), i.e. essentially always.

## Fix Specification

1. `rate = np.hypot(r * np.abs(np.gradient(roll, time_s)), np.abs(np.gradient(axial, time_s)))` with
   `r` = the grip radius of the contact model in use (the topology's `grip_radius_m`, which
   `topology_contact.py:989` already passes into `PadLayout(grip_radius_m=…)`; expose it on
   `TopologyContactModel` if it is not reachable; do not hard-code 0.0127).
2. `np.gradient` on unfiltered slip amplifies noise; keep it but document the sampling assumption, or reuse the
   project's existing low-pass used in `club_fitting/grip_motion.py` if slip traces are noisy (decide from a real
   run, do not add filtering blindly).
3. Do NOT change `SLIP_VELOCITY_THRESHOLD` to compensate.

## Tests to Add

`tests/unit/grip_contact/test_pad_tangential_speed_units.py`: pure roll 0.02 rad/s → 2.54e-4 m/s ± 1e-9 and zero
slip events; pure axial 0.002 m/s → 0.002 m/s and one event; combined → `hypot`.

## Acceptance Criteria

- [ ] Reported pad speed for pure roll equals `r·ω`.
- [ ] Slip-event counts on the reproduction are (0, 0.0).

## Size and Dependencies

S (<50 lines). Independent.

## Reproduction Scripts

- [`slip_units.py.txt`](../evidence/UD-L/slip_units.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
