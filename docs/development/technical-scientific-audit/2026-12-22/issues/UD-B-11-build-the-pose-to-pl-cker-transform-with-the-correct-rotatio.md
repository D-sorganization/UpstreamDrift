# UD-B-11: Build the Pose-to-Plücker Transform With the Correct Rotation, and Unify Composition Order

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-11`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | implementation-bug                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Bug                                                                                                      |
| Suggested Labels         | `bug`, `needs-triage`                                                                                    |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | `UD-B-12`                                                                                                |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/shared/python/physics/_pre_impact_frames.py` (lines 115-118)
- `src/shared/python/spatial_algebra/pose6dof/pose.py` (lines 147-149, 184-185)
- `src/shared/python/spatial_algebra/pose6dof/transform.py` (lines 143-144, 172-173)
- `src/shared/python/spatial_algebra/transforms.py` (lines 47-67)
- `tests/unit/spatial_algebra/test_pose6dof_placement.py` (lines 198-205)

## Problem

`Pose6DOF.to_spatial_transform()` and `Transform6DOF.to_spatial_transform()` return `xtrans(R, p)` where `R` is the body-to-world rotation and `p` the body origin in world coordinates. `xtrans(E, r)` is Featherstone's coordinate transform from frame A to frame B with `E` the rotation taking A-coordinates to B-coordinates and `r` the origin of B expressed in A. With `r = p` (B = body, A = world) the rotation must be `R^T`; passing `R` yields a matrix that is neither the world-to-body nor the body-to-world motion transform. The tests assert only that the result is 6x6. Separately, `Pose6DOF.compose` and `Transform6DOF.compose` apply their operands in opposite orders.

## Evidence

`pose.py:147-149` and `transform.py:172-173`:

```python
    def to_spatial_transform(self) -> Mat6:
        R = self.rotation_matrix
        return xtrans(R, self._position)
```

```python
    def to_spatial_transform(self) -> Mat6:
        return xtrans(self._rotation, self._translation)
```

Composition (`pose.py:184-185`): `R = R1 @ R2` / `p = R1 @ p2 + p1`; (`transform.py:143-144`): `R = other._rotation @ self._rotation` / `t = other._rotation @ self._translation + other._translation`.

Reproduction (`../evidence/UD-B/check_spatial_transform.py.txt`; `P` permutes Pinocchio's `[linear; angular]` ordering to this package's `[angular; linear]`):

```python
pose = Pose6DOF(position=[0.3, -0.2, 0.5], euler_angles=[0.4, -0.3, 0.9])
R, p = pose.rotation_matrix, pose.position
M = pin.SE3(R, p); X = pose.to_spatial_transform()
print(np.abs(X - P @ M.inverse().toActionMatrix() @ P).max(), np.abs(X - P @ M.toActionMatrix() @ P).max())
v_body = np.array([0, 0, 1.0, 0, 0, 0])   # unit spin about the body z-axis through the body origin
```

Output:

```text
kernel vs pinocchio (max abs err): {'crm': 8.88e-16, 'crf': 1.78e-15, 'xtrans': 6.66e-16, 'inv': 2.22e-16, 'mcI': 3.55e-15}
Pose6DOF.to_spatial_transform vs world->body action: 1.541368131610667
Pose6DOF.to_spatial_transform vs body->world action: 1.0188762556597228
Transform6DOF.to_spatial_transform same matrix: True
 true twist in world coords [w; v_O]: [ 0.1358 -0.4553  0.8799  0.0517 -0.1961 -0.1094]
 X @ v_body                         : [ 0.1358 -0.4553  0.8799 -0.1191  0.2944  0.1707]
 X^-1 @ v_body                      : [ 0.2955  0.372   0.8799 -0.362  -0.1162  0.1707]
Pose6DOF a.compose(b).position       : [-1.  0.  0.]
Transform6DOF a.compose(b).translation: [1. 2. 0.]
```

The first line shows the underlying kernel is right: `xtrans(R^T, p)` reproduces Pinocchio's world-to-body action to 6.7e-16 and `inv_xtrans(R^T, p)` the body-to-world action to 2.2e-16. Refutation attempt: neither `X` nor `X^-1` maps the body-frame twist to the correct world-frame twist, so no change of interpretation rescues the current matrix. No caller of `to_spatial_transform` exists under `src/` (tests only); `src/shared/python/physics/_pre_impact_frames.py:115-118` shows the correct handling of the same convention elsewhere in the repository.

## Why It Is Wrong

Featherstone, _Rigid Body Dynamics Algorithms_ (2008), eq. 2.24–2.26: `B_X_A = [[E, 0], [-E r~, E]]` with `E = B_R_A` and `r` the position of B's origin in A coordinates. For a pose stored as (`R = W_R_B`, `p` = origin of B in W) this gives `B_X_W = xtrans(R^T, p)` and `W_X_B = inv_xtrans(R^T, p)`.

## Impact

Any future use of these two public methods to move twists, wrenches or spatial inertias between frames gives wrong linear parts for every pose that is not a pure translation or the identity. The shape-only tests would keep passing. The opposite composition orders of two sibling classes invite sign and order errors when code is moved from one to the other.

## Fix Specification

1. Replace both bodies with `xtrans(R.T, p)` and document: "returns `body_X_world`, the motion transform from world coordinates to this pose's body coordinates, `[angular; linear]` ordering".
2. Add `to_spatial_transform_inverse()` (or a `direction` keyword) returning `world_X_body = inv_xtrans(R.T, p)`.
3. Choose one composition convention for both classes (recommended: `a.compose(b)` means "apply `b` in `a`'s frame", `R = Ra @ Rb`, `p = Ra @ pb + pa`, as `Pose6DOF` does), change the other, and keep a deprecated alias for one release if any caller relies on the old order (a search found none under `src/` for `Transform6DOF.compose` outside its own module; re-check before changing).
4. Replace the two shape-only tests with value tests (below).

## Tests to Add

- `tests/unit/spatial_algebra/test_pose6dof_placement.py::test_pose_to_spatial_transform_moves_twist_correctly` — pose `position=[0.3, -0.2, 0.5]`, `euler=[0.4, -0.3, 0.9]`; world twist of a unit spin about the body z-axis through the body origin is `[R[:,2]; p x R[:,2]]`; `to_spatial_transform() @ that` equals `[0, 0, 1, 0, 0, 0]` to 1e-12, and the inverse transform maps back.
- `::test_spatial_transform_pure_translation` — identity rotation, `p = [1, 0, 0]`, world twist `[0, 0, 1, 0, 0, 0]` (spin about world z through the world origin) becomes `[0, 0, 1, 0, 1, 0]` in body coordinates (the body origin moves with velocity `w x p = (0, 1, 0)`).
- `::test_spatial_transform_matches_pinocchio` — `pytest.importorskip("pinocchio")`; 50 random poses; max abs difference from `P @ SE3(R, p).inverse().toActionMatrix() @ P` below 1e-12.
- `::test_compose_order_consistent_between_pose_and_transform` — `Transform6DOF.from_pose(a).compose(Transform6DOF.from_pose(b))` equals `Transform6DOF.from_pose(a.compose(b))`.

## Acceptance Criteria

- [ ] `to_spatial_transform` equals `xtrans(R.T, p)` and its direction is documented.
- [ ] Value tests replace the shape-only tests.
- [ ] `Pose6DOF` and `Transform6DOF` compose in the same order.

## Size and Dependencies

S (<100 lines). No dependencies.

## Reproduction Scripts

- [`check_spatial_transform.py.txt`](../evidence/UD-B/check_spatial_transform.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
