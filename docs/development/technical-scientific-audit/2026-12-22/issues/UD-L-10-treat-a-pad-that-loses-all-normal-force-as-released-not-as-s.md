# UD-L-10: Treat a Pad That Loses All Normal Force as Released, Not as Still Held

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-10`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | implementation-bug                                                                                        |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Bug                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | `UD-L-07`                                                                                                 |
| Related                  | None                                                                                                      |
| Shares Files With        | `UD-L-09`, `UD-L-11`                                                                                      |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/grip_contact/grip_loss_evaluator.py` (lines 140-144, 140-150)
- `src/shared/python/grip_contact/grip_loss_state.py`
- `src/shared/python/grip_contact/grip_margin.py` (lines 65-74)

## Problem

When a pad's normal force falls below `normal_floor_n` its margin is the `UNLOADED` sentinel and the evaluator
`continue`s without advancing the pad's state machine. A pad (or a whole hand) that was holding and then opens
completely stays `HELD` forever; no slip or release time is reported.

## Evidence

`grip_loss_evaluator.py:140-144`:

```python
                margin = margins[0]
                margin_trace[label].append(margin)
                if margin == UNLOADED:
                    state_trace[label].append(runtimes[patch_idx].state.value)
                    continue
```

Reproduction (`../evidence/UD-L/grip_loss.py.txt`, part 2): normal force 100 N until t = 0.1 s then 0; constant 20 N tangential demand.

```python
fn = np.where(t < 0.1, 100.0, 0.0)[:, None]; ft = np.full((201, 1), 20.0)
rep2 = GripLossEvaluator(GripLossPhysicsConfig(friction=0.8, normal_floor_n=1.0, thresholds=thr)).evaluate(
    GripLoadSeries("demo", "demo", ("lead:0",), t, fn, ft))
print(rep2.first_slip_s, rep2.first_release_s, rep2.state_trace["lead:0"][-1], rep2.margin_trace["lead:0"][-1])
```

Actual output:

```text
(2) normal force -> 0 at t=0.1 s: first_slip_s = None  first_release_s = None  final state = HELD  final margin = UNLOADED
```

## Why It Is Wrong

With zero normal force the friction capacity is zero; any tangential demand exceeds it. Loss of normal force is the
limiting case of grip loss, not a neutral state. `UNLOADED` is a sensible exclusion for the _minimum-margin
statistic_ (`grip_margin.py:7-8`), but not for a breakaway state machine.

## Impact

The most complete failure (hand opens, pad lifts off) is reported as no grip loss. Combined with UD-L-07 and UD-L-09
the predictor cannot be relied on for its stated purpose.

## Fix Specification

1. Track per pad whether it has ever been loaded (`normal ≥ normal_floor_n`). For a pad that has been loaded and
   is now below the floor: call `advance_patch_state` with `margin = -math.inf` (or add an explicit
   `GripPatchState.RELEASED` transition "contact lost" in `grip_loss_state.py`) so the dwell logic still applies and `first_release_s` is set.
2. A pad that has never been loaded stays excluded (state `UNLOADED`/`INACTIVE` — add a distinct state value
   rather than reporting `HELD`).
3. Add a hand-level summary: when every pad of a role is released or never loaded, record `hand_release_s[role]`.
4. Keep the `UNLOADED` exclusion in `grip_margin.min_loaded_margin` (`grip_margin.py:65-74`) unchanged. Do NOT lower `normal_floor_n` to hide this.

## Tests to Add

`tests/unit/grip_contact/test_grip_loss_unloaded.py`: the reproduction → `first_release_s == 0.1 ± 0.001`, final
state `RELEASED`; a never-loaded pad → state `INACTIVE`, no release time; a momentary single-sample dropout shorter
than `min_release_dwell_s` → no release.

## Acceptance Criteria

- [ ] The reproduction reports a release at 0.1 s.
- [ ] Never-loaded pads are not reported as `HELD`.

## Size and Dependencies

S–M (≈120 lines). Touches `grip_loss_state.py`; after UD-L-07.

## Reproduction Scripts

- [`grip_loss.py.txt`](../evidence/UD-L/grip_loss.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
