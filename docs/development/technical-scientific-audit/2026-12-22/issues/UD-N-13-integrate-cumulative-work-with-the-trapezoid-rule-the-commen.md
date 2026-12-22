# UD-N-13: Integrate Cumulative Work With the Trapezoid Rule the Comment Promises

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-13`                                                                                                        |
| Severity                 | Low                                                                                                              |
| Category                 | numerical-method                                                                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Physics                                                                                                          |
| Suggested Labels         | `physics`, `needs-triage`                                                                                        |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 3                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | None                                                                                                             |
| Shares Files With        | None                                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `src/shared/python/plotting/energy.py` (lines 392-398)

## Problem

`plot_cumulative_work` says it integrates power by the trapezoidal rule but sums `P[k]·(t[k] − t[k−1])`, a
right-endpoint rectangle rule. For power that rises steeply through the downswing this overstates work.

## Evidence

```python
    # Compute cumulative work via trapezoidal integration
    n_joints = powers.shape[1]
    work = np.zeros_like(powers)
    dt = np.diff(times, prepend=times[0])

    for j in range(n_joints):
        work[:, j] = np.cumsum(powers[:, j] * dt)
```

Reproduction (`../evidence/UD-N/t8_fitmetrics_work.py.txt`: `P(t) = 4000 (t/0.25)³` W sampled at 100 Hz for 0.25 s; exact work 250 J):

```
work: shipped rectangle rule 270.40 J; trapezoid 250.40 J; exact 250.00 J; shipped error +8.2% vs trapezoid +0.16%
```

## Why It Is Wrong

The right-endpoint rule is first-order accurate; its error for a monotone integrand is about
`½·dt·(P_end − P_start)` (here ½·0.01·4000 = 20 J). The trapezoid rule is second-order and is what the
comment states.

## Impact

"Cumulative Work by Actuator" plot only; +8 % in the example at 100 Hz, shrinking linearly with sample rate.

## Fix Specification

1. Replace the loop by `work = scipy.integrate.cumulative_trapezoid(powers, times, axis=0, initial=0.0)` (scipy is already a dependency; otherwise `np.concatenate([[0], np.cumsum(0.5*(P[1:]+P[:-1])*np.diff(t)[:, None], axis=0)])`).
2. Keep the comment.

## Tests to Add

`tests/unit/plotting/test_energy_plots.py::test_cumulative_work_uses_trapezoid` — recorder stub with the cubic power above; the last plotted y-value is 250.4 J within 0.1 J.

## Acceptance Criteria

- [ ] Reproduction prints 250.40 J for the shipped rule.

## Size and Dependencies

S (<20 lines). Independent.

## Reproduction Scripts

- [`t8_fitmetrics_work.py.txt`](../evidence/UD-N/t8_fitmetrics_work.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
