# UD-N-03: Make SharedPuttingEngine State Restoration Reproduce the Trajectory

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-03`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | implementation-bug                                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Confirmed by independent verifier                                                                                |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Bug                                                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                                                            |
| Size                     | M                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 2                                                                                                                |
| Depends On               | `UD-N-01`                                                                                                        |
| Related                  | `UD-N-04`                                                                                                        |
| Shares Files With        | `UD-N-05`                                                                                                        |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Own runs, flat stimp-10 green, 2 m/s start, undisturbed rest at 2.105 m. Restoring a checkpoint at 0.2, 0.5, 1.0 or 2.0 s moves the rest position by −0.75, −0.58, −0.35 and −0.06 m. Calling `set_control` with zeros before every 10 ms step stops the ball at 0.49 m. Re-planning from the same position and velocity with rolling spin agrees to about 1 mm. **Severity lowered to Medium:** a plain putt is right, and no production code in `src/` creates a checkpoint manager. The live route is an API simulation of `putting_green` that sends `control_inputs` (read, not run). The dashboard's post-hoc numbers are not corrupted, because each frame is evaluated at the state just set; only the engine's later motion changes. **Fix note:** replanning from interpolated samples leaves about 1 mm, so the 1e-6 m test needs the original trajectory restored, not only spin.

## Locations

- `src/engines/physics_engines/putting_green/python/shared_engine.py` (lines 162-170, 176-181, 295-304, 295-307)
- `tests/unit/engines/putting_green/test_shared_engine.py`

## Problem

The engine re-plans the whole putt on every `set_state`, `set_control` and `restore_checkpoint`, and it
always builds the starting `BallState` with zero spin. A zero-spin ball is treated by the solver as freshly
struck, so it skids again. Restoring a checkpoint taken mid-roll (or simply re-setting the state the engine
just reported) therefore throws the ball back into the skid phase and changes where it stops. Any generic
tool that walks an engine through recorded states (the dashboard's post-hoc analysis does exactly
`set_state(q, v)` per frame) alters the putt it is analysing.

## Evidence

`shared_engine.py:295-304`:

```python
    def _recompute_trajectory(self) -> None:
        """Re-plan the whole putt from the current state via ``simulate_ball``."""
        self._v0 = self._v.copy()
        self._traj_t0 = self._time
        ball = BallState(
            x_m=float(self._q[0]),
            y_m=float(self._q[1]),
            vx_mps=float(self._v[0]),
            vy_mps=float(self._v[1]),
        )
        self._result = simulate_ball(ball, self._surface)
```

`solver.py:383-390` selects `Mode.SLIDE` whenever `spin * R != speed`. Reproduction (`../evidence/UD-N/t2_stimp_engine.py.txt`, flat stimp-10 green, 2.0 m/s start):

```python
eng = SharedPuttingEngine(planar(0.0, 10.0)); eng.set_state([0, 0], [2.0, 0.0])
# step to t = 1.0 s (ball is rolling), read (q, v), run to rest -> x_rest_a
# second engine: same, but at t = 1.0 s call set_state(q, v) with the values just read -> x_rest_b
```

```
state at 1.0 s: [1.26891899 0.        ] [0.95776971 0.        ]
rest x without restore 2.1048 m; after re-setting the same (q,v) at t=1s: 1.7509 m; diff 0.3538 m
```

Refutation attempts: the module docstring (lines 10–20) says dynamics _queries_ assume steady rolling
because "a `(q, v)` pair has no slide/spin channel", but says nothing about restoration changing the
trajectory; `_get_extra_checkpoint_state`/`_restore_extra_checkpoint_state` exist on the base class and are
not overridden here to carry spin. `tests/unit/engines/putting_green/test_shared_engine.py` has
`test_set_state_round_trip` (state equality only) and no test that a restore preserves the rest position.

## Why It Is Wrong

A checkpoint must capture enough state that restoring it and continuing gives the same future (that is the
purpose of `save_checkpoint`/`restore_checkpoint` in `BasePhysicsEngine`). The ball's state on the green is
`(x, y, vx, vy, spin)`; dropping spin makes the map state → future non-injective. Physically, a ball that
has been rolling for a second cannot start skidding again; the re-plan loses `(2/7)` of its speed to a
second skid (0.958 → 0.684 m/s), i.e. about half of its remaining kinetic energy.

## Impact

Rest position error of 17 % in the reproduction (0.35 m on a 2.1 m putt); the error applies to every
workflow that restores or re-sets state mid-putt: counterfactual tools, the dashboard post-hoc analysis
loop (`dashboard/_recorder_analysis.py:42-45`), `set_control` (each call re-skids), and checkpoint-based
replay. Plain `set_state` once then `step` is unaffected.

## Fix Specification

1. Store the spin channel in the engine: add `self._spin_rad_s: float | None = None` (None = "freshly struck, unknown spin → solver default").
2. In `_sample_trajectory`, also interpolate the sample's spin (samples already carry spin: `rec.record(t, x, y, height, speed, spin, mode)`) and store it in `self._spin_rad_s`; when the sampled mode is `ROLL` set it to `speed / GOLF_BALL_RADIUS_M`.
3. Override `_get_extra_checkpoint_state` / `_restore_extra_checkpoint_state` to save and restore `{"spin_rad_s": ..., "traj_t0": ..., "v0": ...}`.
4. `restore_checkpoint`: restore time, q, v and spin, then re-plan with `BallState(..., spin_rad_s=self._spin_rad_s)` so the solver's initial mode is `ROLL` when the ball was rolling.
5. `set_state(q, v)`: keep today's meaning for a _new_ putt (spin unknown → 0) but add a keyword `spin_rad_s: float | None = None`; when the caller passes the `(q, v)` the engine currently holds (allclose at 1e-12) do **not** re-plan at all (idempotent).
6. `set_control(u)`: apply the impulse to velocity, keep the current spin (the impulse acts at the centre of mass in this point-mass adapter) and re-plan with it.
7. Do not change `putting_dynamics.simulate_ball`.

## Tests to Add

`tests/unit/engines/putting_green/test_shared_engine.py`:

- `test_restore_checkpoint_mid_roll_preserves_rest_position` — run to rest → `x_a`; rerun, checkpoint at 1.0 s, step 0.2 s, restore, run to rest → `x_b`; `abs(x_a − x_b) < 1e-6 m`.
- `test_reapplying_current_state_is_idempotent` — `set_state(*engine.get_state())` mid-roll leaves the rest position unchanged to 1e-9 m.
- `test_zero_control_does_not_change_trajectory` — `set_control(np.zeros(2))` mid-roll leaves the rest position unchanged to 1e-9 m.

## Acceptance Criteria

- [ ] The three tests above pass; the reproduction prints a difference below 1e-6 m.
- [ ] Checkpoints round-trip spin (`save_checkpoint` → `restore_checkpoint` → `save_checkpoint` gives equal extra state).
- [ ] No change to results of a single `set_state` followed by stepping (existing tests untouched).

## Size and Dependencies

M (≈120 lines with tests). Do together with UD-N-04 (same file).

## Reproduction Scripts

- [`t2_stimp_engine.py.txt`](../evidence/UD-N/t2_stimp_engine.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
