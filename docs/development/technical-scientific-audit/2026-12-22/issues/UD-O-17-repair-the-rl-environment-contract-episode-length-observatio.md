# UD-O-17: Repair the RL Environment Contract (Episode Length, Observation Shape, Reset Behaviour, Silent Zeros)

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-17`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
| Auditor Confidence       | Confirmed-By-Reading                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | L                                                                                            |
| Suggested Assignee       | Senior agent or interactive session                                                          |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-02`                                                                                    |
| Related                  | None                                                                                         |
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none (`SPEC.md:2254` lists RL integration as in progress)                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/learning/rl/base_env.py` (lines 156-169, 259-265)
- `src/learning/rl/configs.py` (lines 114, 99-114)
- `src/learning/rl/humanoid_envs.py` (lines 215)
- `src/learning/rl/manipulation_envs.py` (lines 193, 294-296, 83)

## Problem

Five independent defects in the Gymnasium environments:

1. **Off-by-one truncation.** `truncated` is evaluated before the step counter is incremented, so episodes run
   `max_episode_steps + 1` steps.
2. **Declared vs produced observation size.** `ObservationConfig.get_obs_dim` multiplies by `history_length`,
   but no environment stacks history (`history_length` is used nowhere else in `src/learning/rl/`). The
   humanoid environments also never append end-effector terms, while the declared space counts them with the
   base default `n_ee = 1` when `include_ee_pos`/`include_ee_vel` are set. In both cases the declared
   `observation_space` shape differs from the array returned by `step`.
3. **Reset randomisation off by default despite the comment.** `if options and options.get("randomize_init",
True)` is false when `options is None` (the normal `env.reset()` call), and the randomisation itself is
   guarded by `hasattr(self.engine, "set_joint_positions")`, which real engines lack (UD-O-02).
4. **Target drift.** Pick-and-place reset adds a random offset to the _current_ object and target positions
   instead of to the nominal ones; positions random-walk across episodes.
5. **Silent zero observations.** `_validate_engine_contract` checks joint, IMU and contact getters, but not
   `get_ee_position`/`get_ee_velocity`; when the engine lacks them the manipulation environments substitute
   zeros (`ee_pos = np.zeros(3)`), so a policy can be "trained" on an engine that provides no end-effector
   feedback — the central observation of a manipulation task. The configured `ActionMode` is never consulted (actions are always
   applied as torques), and the uprightness term assumes a `[w, x, y, z]` quaternion without checking the
   engine convention.

## Evidence

`base_env.py:259-265`:

```python
        truncated = self._step_count >= self.task_config.max_episode_steps
        ...
        # Update state
        self._step_count += 1
```

`configs.py:114`: `return dim * self.history_length`.
`humanoid_envs.py:215`: `if options and options.get("randomize_init", True):`.
`manipulation_envs.py:294-296`:

```python
            self._object_pos = self._object_pos + self.np_random.uniform(
                -0.1, 0.1, size=3
            )
```

(`_object_pos` is otherwise only assigned in `__init__`, `manipulation_envs.py:83`.)
`manipulation_envs.py:193`: `ee_pos = np.zeros(3)`.
Not executed: Gymnasium is not installed in the audit environment.

## Why It Is Wrong

Gymnasium's time-limit semantics: an episode with `max_episode_steps = N` returns `truncated=True` on the N-th
`step`. `observation_space.contains(obs)` must hold for every returned observation (checked by
`gymnasium.utils.env_checker.check_env`). A reset must sample from a stationary initial-state distribution.

## Impact

Returns are computed over N+1 steps; vectorised wrappers and replay buffers that validate shapes fail or, worse,
broadcast; after k resets the object may be up to `0.1·k` m from its nominal position (standard deviation
`0.058·sqrt(k)` m per axis); policies can be trained against all-zero observations without any error.

## Fix Specification

1. `base_env.step`: increment `self._step_count` before computing
   `truncated = self._step_count >= max_episode_steps`.
2. Observation contract: implement history stacking in `_get_observation` (deque of length `history_length`,
   filled with the first observation at reset) and the `include_ee_pos/include_ee_vel` terms; if an
   environment cannot provide a configured term, raise `ValueError` at construction. Add
   `assert self.observation_space.contains(obs)` in `reset` and `step` under `__debug__`.
3. Reset: `randomize = True if options is None else options.get("randomize_init", True)`; use the state helper
   from UD-O-02 and raise if the engine cannot be set.
4. Manipulation reset: store `self._nominal_object_pos/_nominal_target_pos` in `__init__` and sample
   `nominal + uniform(−0.1, 0.1)`.
5. Extend `_required_engine_methods` (`base_env.py:156-169`) with `get_ee_position`/`get_ee_velocity` when the
   corresponding flags are set, and delete every zero fall-back for a missing engine capability (the
   joint-state fall-backs are already unreachable after validation).
6. `ActionMode`: dispatch on it (torque → `set_joint_torques`; position/velocity → PD to torque with
   configured gains) or raise `NotImplementedError` for unsupported modes at construction.
7. Quaternion: obtain the base "up" vector through one helper that documents and asserts the engine's
   convention (unit norm; convention flag on the engine adapter).
8. Add the control decimation as an explicit `sim_steps_per_control` parameter (default 1) and document it.

## Tests to Add

`tests/learning/test_rl_env_contract.py` (skip cleanly when Gymnasium is missing; use `MockPhysicsEngine`):

- `test_episode_truncates_after_exactly_max_steps` (N = 5 → `truncated` first true on the 5th step).
- `test_observation_matches_space` for `history_length ∈ {1, 3}` and with end-effector terms.
- `test_gymnasium_check_env_passes` (`gymnasium.utils.env_checker.check_env`).
- `test_reset_is_stationary`: 200 resets → object position mean within 0.03 m of nominal and all within
  ±0.1 m.
- `test_reset_randomises_by_default` (two default resets with different seeds differ).
- `test_missing_capability_raises_at_construction`.
- `test_seeded_rollouts_are_identical`.

## Acceptance Criteria

- [ ] `check_env` passes for every environment class in `src/learning/rl/`.
- [ ] `grep -n "np.zeros(3)" src/learning/rl/manipulation_envs.py` shows no capability fall-backs.

## Size and Dependencies

L. Split: PR-A items 1, 3, 4 with tests (S); PR-B items 2 and 5 (M); PR-C items 6–8 (M). Item 3 depends on
UD-O-02.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
