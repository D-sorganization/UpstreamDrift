# UD-B-12: Handle Gimbal Lock and Non-Unit Input in `quaternion_to_euler`

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-12`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | numerical-method                                                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Not independently re-verified                                                                            |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | `UD-B-11`, `UD-R-16`                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/shared/python/spatial_algebra/pose6dof/pose.py` (lines 55)
- `src/shared/python/spatial_algebra/pose6dof/rotations.py` (lines 82-106, 93-104)

## Problem

`quaternion_to_euler` checks that its input is not the zero quaternion but does not normalise it, whereas the sibling `quaternion_to_rotation_matrix` does. At pitch = ±90 degrees it clamps the pitch but still takes roll and yaw from `atan2` expressions whose arguments are both zero up to rounding, so the returned triple does not represent the input rotation. `Pose6DOF.from_quaternion` and `Pose6DOF.rotate_euler` go through this function.

## Evidence

`rotations.py:93-104`:

```python
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]

    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w * y - z * x)
    pitch = np.copysign(np.pi / 2, sinp) if np.abs(sinp) >= 1 else np.arcsin(sinp)

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
```

Reproduction (`../evidence/UD-B/check_rotations.py.txt`; "err" is the max abs difference between the rotation matrix rebuilt from the returned Euler angles and the original matrix):

```python
for pitch in (np.pi/2, -np.pi/2, np.pi/2 - 1e-9, np.pi/2 - 1e-6):
    e = np.array([0.3, pitch, 0.5]); Rm = R.euler_to_rotation_matrix(e); q = R.euler_to_quaternion(e)
    e_m = R.rotation_matrix_to_euler(Rm); e_q = R.quaternion_to_euler(q)
e = np.array([0.3, 0.4, 0.5]); q = R.euler_to_quaternion(e); print(R.quaternion_to_euler(q), R.quaternion_to_euler(2*q))
```

Output:

```text
generic round-trip worst error: 4.98212582300539e-15
pitch=+1.570796327: matrix->euler [-0.2       1.570796  0.      ] err 3.03e-17 | quat->euler [0.124355 1.570796 0.205395] err 1.18e-01
pitch=-1.570796327: matrix->euler [ 0.8      -1.570796  0.      ] err 2.94e-17 | quat->euler [ 0.244979 -1.570796  0.244979] err 2.47e-01
pitch=+1.570796326: matrix->euler [-0.2       1.570796  0.      ] err 9.55e-10 | quat->euler [0.3      1.570796 0.5     ] err 3.00e-08
pitch=+1.570795327: matrix->euler [-0.2       1.570796  0.      ] err 9.55e-07 | quat->euler [0.3      1.570795 0.5     ] err 1.49e-10
quat->euler unit: [0.3 0.4 0.5]  2*q: [1.125456 1.570796 1.439514]  (quaternion_to_rotation_matrix normalises, quaternion_to_euler does not)
```

Refutation attempt: away from the singularity (2000 random orientations with |pitch| <= 1.5 rad) the function is accurate to 5e-15, and 1e-9 rad from the singularity it still returns a valid representation, so the defect is confined to the exact gimbal configuration and to non-unit input.

## Why It Is Wrong

For the ZYX convention `R = Rz(yaw) Ry(pitch) Rx(roll)`, at `pitch = +pi/2` only `roll - yaw` is determined (at `-pi/2`, `roll + yaw`); a valid extraction sets one of them to zero and recovers the combination from the remaining matrix or quaternion terms, as `rotation_matrix_to_euler` in the same file does. The formulas used assume a unit quaternion (`1 - 2(x^2 + y^2)` etc.); for `|q| = 2` the term `sinp` is four times too large, which is why a 0.4 rad pitch is reported as pi/2.

## Impact

A pose built from a quaternion at exactly ±90 degrees pitch (a club or forearm pointing straight up or down along the reference axis — not exotic in a golf swing parameterisation) is stored with a rotation error of 0.12–0.25 in matrix entries (roughly 7–14 degrees). A quaternion that is slightly off unit norm — typical of file data and of integrated quaternions — yields Euler angles with an error proportional to the norm error, with no warning.

## Fix Specification

1. Replace the body after validation with `return rotation_matrix_to_euler(quaternion_to_rotation_matrix(quat))`: the matrix path normalises and already has a correct gimbal branch (verified to 3e-17 at ±pi/2).
2. If a direct formula is preferred for speed, first divide by the norm, then when `abs(sinp) >= 1 - 1e-10` set `yaw = 0`, `pitch = copysign(pi/2, sinp)` and `roll = 2 * atan2(x, w)` (this holds for both signs of `sinp`: at +pi/2 it equals `roll - yaw`, at -pi/2 `roll + yaw`; use the matrix branch as the oracle in tests).
3. Decide whether clearly non-unit input (`abs(norm - 1) > 1e-6`) should raise instead of being normalised, and apply the same rule to `quaternion_to_rotation_matrix`; document it.

## Tests to Add

- `tests/unit/spatial_algebra/test_rotations.py::test_quaternion_to_euler_at_gimbal_lock` — for `e = [0.3, ±pi/2, 0.5]`: `euler_to_rotation_matrix(quaternion_to_euler(euler_to_quaternion(e)))` equals `euler_to_rotation_matrix(e)` to 1e-12.
- `::test_quaternion_to_euler_scale_invariant` — `quaternion_to_euler(2 * q)` equals `quaternion_to_euler(q)` to 1e-12 (or raises, per the decision in step 3).
- `::test_pose_from_quaternion_at_vertical` — `Pose6DOF.from_quaternion` at pitch = pi/2 reproduces the input rotation matrix to 1e-12.
- `::test_roundtrip_near_gimbal` — pitch = `pi/2 - 10**-k` for k = 3..12: matrix error below 1e-6.

## Acceptance Criteria

- [ ] Exact gimbal-lock inputs round-trip to the same rotation matrix.
- [ ] Non-unit quaternions are normalised or rejected consistently across the module.
- [ ] Existing generic round-trip accuracy (5e-15) is unchanged.

## Size and Dependencies

S (<100 lines). No dependencies.

## Reproduction Scripts

- [`check_rotations.py.txt`](../evidence/UD-B/check_rotations.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
