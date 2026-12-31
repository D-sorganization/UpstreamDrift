# UD-J-09: Fix Marker-to-Body Mapping in the MuJoCo Regressor Provider

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-09`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | implementation-bug                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Not independently re-verified                                                                           |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Bug                                                                                                     |
| Suggested Labels         | `bug`, `needs-triage`                                                                                   |
| Size                     | S                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | None                                                                                                    |
| Shares Files With        | `UD-J-08`                                                                                               |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Locations

- `src/shared/python/estimation/mosaic/mujoco_regressor.py` (lines 266-289, 281-284)

## Problem

`_resolve_body_and_offset` converts a zero-based `link_index` to a MuJoCo body id with
`if body_id < moving_bodies[0]: body_id = moving_bodies[body_id]`. `moving_bodies[0]` is 1 (the world body is
0), so only index 0 is translated; indices 1, 2, … are used as raw body ids and land one body too early.
Markers on link 1 are placed on link 0, markers on link 2 on link 1, and so on.

## Evidence

`mujoco_regressor.py:281-284`:

```python
    body_id = int(link_idx)
    if body_id < moving_bodies[0]:
        body_id = moving_bodies[body_id]
```

`../evidence/UD-J/run.sh.txt r01_mujoco_regressor.py`, one marker on each link of a 3-link chain (`PlanarMarkerSet` with
`link_index = [0, 1, 2]`, which `_extract_marker_info` accepts at line 268):

```
analytic planar chain marker xy:
 [[0.095534 0.029552]
 [0.766742 0.186997]
 [1.241302 0.163994]]
MujocoRegressorModel marker xy:
 [[0.095534 0.029552]
 [0.095534 0.029552]
 [0.766742 0.186997]]
per-marker position error [m]: [0.       0.689427 0.475117]
```

Refutation attempt: a container exposing `body_id` (already MuJoCo ids) happens to work for ids ≥ 1, so the
branch was probably written for that case; but the same function serves `link_index` containers and no test
calls `marker_positions` or `marker_jacobians` on the MuJoCo provider.

## Why It Is Wrong

For a serial chain MuJoCo body ids are `link_index + 1`. The correct mapping depends on which attribute the
container exposes, not on the numeric value: a value of 1 is ambiguous (link 1 = body 2, or body 1).

## Impact

Marker predictions and marker Jacobians of every link except the first are wrong by a link length (0.5–0.7 m
in the example) when the MuJoCo provider is used with the planar marker container; the observation residual
of an identification would be dominated by this error. No production caller today (tests only).

## Fix Specification

1. Change `_extract_marker_info` to return a third element `index_kind: Literal["link", "body"]`.
2. `_resolve_body_and_offset(moving_bodies, index, offset, index_kind)`: for `"link"` return
   `moving_bodies[index]` after `require(0 <= index < len(moving_bodies), ...)`; for `"body"` return `index`
   after `require(index in moving_bodies, ...)`.
3. Update the two call sites (`marker_positions`, `marker_jacobians`).
4. See Open Questions for the separate matter of what `marker_jacobians` should return; do not change its
   return semantics in this PR.

## Tests to Add

`tests/unit/estimation/mosaic/test_mujoco_regressor.py`:

- `test_marker_positions_match_planar_chain`: the 3-link MJCF of `r01` against
  `PlanarChain.marker_positions` for markers on links 0, 1, 2, `atol=1e-9`.
- `test_marker_body_id_container_unchanged`: a container with `body_id=[1, 2, 3]` gives the same positions.
- `test_marker_index_out_of_range_raises`.

## Acceptance Criteria

- [ ] Per-marker error against the analytic chain is below 1e-9 m for all links.
- [ ] `link_index` and `body_id` containers are distinguished by attribute, not by value.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`run.sh.txt`](../evidence/UD-J/run.sh.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
