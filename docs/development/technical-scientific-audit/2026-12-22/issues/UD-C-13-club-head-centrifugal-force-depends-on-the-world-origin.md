# UD-C-13: Club-Head "Centrifugal Force" Depends on the World Origin

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-13`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | None                                                                   |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/kinematic_forces/analyzer.py` (lines 387-482)

## Problem

The centrifugal component of the club-head "apparent force" is obtained by projecting onto
`club_pos / ‖club_pos‖`, where `club_pos` is the club head's position in the **world frame** — i.e. the
radial direction is measured from the world origin, not from any rotation centre. Translating the whole
model changes the reported centrifugal force. The apparent force itself is a least-squares solve of
`Jᵀ F = c_joint`, which is under-determined for `nv > 3` and over-determined for `nv < 3`, and the
`qacc` argument is unused.

## Evidence

`analyzer.py:420`: `club_pos = self._perturb_data.xpos[self.club_head_id].copy()`
`analyzer.py:470`: `apparent_force = np.linalg.lstsq(jacp_curr.T, joint_coriolis, rcond=None)[0]`
`analyzer.py:472`: `centrifugal_direction = club_pos / (`
`../evidence/UD-C/r02_batch.py.txt` G: identical double pendulum with its base at x = 0 vs x = 5 m: apparent force identical
(`[0.2967 0 -0.1254]`) but centrifugal `[0.0742 0 -0.2057]` vs `[0.2534 0 0.0593]`.

## Why It Is Wrong

A physical force decomposition must be invariant under a rigid translation of the inertial frame
origin. Centripetal acceleration of a point on a path is `−(v²/ρ) n̂` with `n̂` the path's principal
normal; for a point on a rigid link it is `ω × (ω × r)` with `r` from the instantaneous rotation
axis. Refutation attempt: confirmed that the only thing changed between the two runs is the base offset.

## Impact

`centrifugal_force`/`coriolis` split for the club head is arbitrary for any model not rooted at the world
origin (all golf humanoids stand at non-zero positions).

## Fix Specification

1. Compute the task-space velocity-product acceleration directly: `a_vp = J̇ q̇` at the club head
   (`mj_jacDot` where the pinned MuJoCo provides it, otherwise `mj_objectAcceleration` with `qacc = 0` and
   gravity disabled) and the
   apparent force as `m_eff · a_vp` or, if a force on the head mass is intended, `m_head · a_vp`.
2. Decompose with the path geometry: tangent `t̂ = v/‖v‖`; centripetal part = component of `a_vp`
   orthogonal to `t̂`; tangential part = component along `t̂`. No world-origin vectors.
3. Remove the unused `qacc` parameter or implement it; stop silently clamping the input configuration
   (`:238`) — raise or return a flag when the state violates joint limits.

## Tests to Add

- `test_kinematic_forces.py::test_club_head_forces_invariant_to_world_translation`.
- `::test_single_pendulum_centripetal_matches_m_omega2_r` — analytic check.

## Acceptance Criteria

- [ ] Translating the model root leaves all returned vectors unchanged (1e-10).
- [ ] Single-pendulum centripetal magnitude equals `m ω² r` (1e-8).

## Size and Dependencies

M.

## Reproduction Scripts

- [`r02_batch.py.txt`](../evidence/UD-C/r02_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
