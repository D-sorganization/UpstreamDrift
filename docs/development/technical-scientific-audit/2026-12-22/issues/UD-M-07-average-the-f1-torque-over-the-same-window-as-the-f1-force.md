# UD-M-07: Average the F1 Torque Over the Same Window as the F1 Force

| Field                    | Value                                                                                     |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-07`                                                                                 |
| Severity                 | Medium                                                                                    |
| Category                 | implementation-bug                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                      |
| Independent Verification | Not independently re-verified                                                             |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V |
| Suggested Issue Template | Bug                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                     |
| Size                     | S                                                                                         |
| Suggested Assignee       | Low-level agent                                                                           |
| Wave                     | 2                                                                                         |
| Depends On               | None                                                                                      |
| Related                  | `UD-M-01`                                                                                 |
| Shares Files With        | None                                                                                      |
| Owner Decision Needed    | No                                                                                        |
| Prior Coverage           | None.                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                            |

## Locations

- `src/bunkershot3d/solvers/mpm/solver.py` (lines 300, 415-416, 918-928, 955-957)

## Problem

`PlaneStrainMPMSolver._result` builds one `Wrench` from a force averaged over the trailing
`averaging_window_s` (0.2 ms by default) and a torque averaged over the trailing tenth of the _steps_. The
two windows coincide only by accident. In the repository's own test march the torque window is 1.9 times
longer than the force window and the reported torque is 24 % smaller than the torque over the force
window.

## Evidence

`solver.py:918-928` and `:955-957`:

```python
        window = min(self.averaging_window_s, run.duration_s)
        stress_part, flux_part = run.force_split(window)
        ...
        torque_y = float(
            np.mean(
                [step.contact_torque_n for step in run.steps[-_torque_window(run) :]]
            )
        )
...
def _torque_window(run: MPMRun) -> int:
    """Steps in the trailing averaging window, at least one."""
    return max(1, min(run.n_steps, len(run.steps) // 10 or 1))
```

The documented contract (`solver.py:415-416`): "averaging_window_s: Trailing window the reported wrench
is averaged over."

Reproduction (`../evidence/UD-M/repro_f1_windows.py.txt`; `TestRunTrace` case through the public `solver.run`):

```python
window = min(solver.averaging_window_s, run.duration_s)
sel = t >= (t[-1] - window)                       # the force window, as solver.py:300 selects it
torque = np.array([s.contact_torque_n for s in run.steps])
force = np.array([s.contact_force_n_per_m for s in run.steps])
nt = _torque_window(run)
```

```text
steps=365 dt=1.069e-05s duration=3.901 ms  averaging_window_s=2.0e-04
force window : last 19 steps = 203 us
torque window: last 36 steps = 385 us   (len(steps)//10)
torque averaged over the torque window (reported) =    -12.501 N
torque averaged over the force  window            =    -16.360 N   -> reported/consistent = 0.764
force  averaged over the force  window (reported) = [-1576.07174669  1268.80918278]
force  averaged over the torque window            = [-1442.41889795  1002.84914621]
implied moment arm |M|/|F|: reported pair -6.18 mm vs same-window pair -8.09 mm
```

## Why It Is Wrong

A wrench is a force and a moment of the same load. Averaging them over different intervals of a load that
is still changing gives a pair that belongs to no instant and no interval: the line of action implied by
`M/F` moves from 8.1 mm to 6.2 mm from the reference point purely through the bookkeeping. The mismatch
also scales with run length and step size, because one window is in seconds and the other in step counts;
a longer march or a finer grid changes the reported torque with no change in physics.

## Impact

The torque in every F1 `SolverResult.wrench`, and anything derived from its line of action (pitching
moment on the head, the rotation coupling tracked under issue #9544), is inconsistent with the force
beside it. F1 club loads are refused quantities, which bounds the exposure to cross-tier shape and timing
comparisons and to anyone reading the wrench directly.

## Fix Specification

1. Add `MPMRun.averaged_torque_n(window_s: float) -> float` next to `averaged_force_n_per_m`, using the
   same selection (`times >= times[-1] - window_s`, `solver.py:300`).
2. In `_result` replace the `np.mean([...][-_torque_window(run):])` expression with
   `run.averaged_torque_n(window)`.
3. Delete `_torque_window`.

## Tests to Add

- `test_the_wrench_uses_one_window`: build an `MPMRun` whose per-step force has a constant direction and a
  magnitude that ramps linearly over the run, and whose per-step torque is exactly `arm * |force|` with a
  constant `arm`; assert the reported `torque_y / |force|` equals `arm` to 1e-12. Fails today whenever the two windows differ.
- `test_the_torque_window_is_in_seconds`: two synthetic runs with the same force/torque history sampled
  at different step sizes report the same torque.

## Acceptance Criteria

- [ ] In the `TestRunTrace` case the wrench torque equals the per-step torque averaged over the last `averaging_window_s` (−16.36 N per unit width with today's contact ledger), times the width.
- [ ] `_torque_window` is gone and no step-count window remains in `_result`.

## Size and Dependencies

S. Independent. UD-M-01 changes the torque values themselves; the two fixes can land in either order.

## Reproduction Scripts

- [`repro_f1_windows.py.txt`](../evidence/UD-M/repro_f1_windows.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
