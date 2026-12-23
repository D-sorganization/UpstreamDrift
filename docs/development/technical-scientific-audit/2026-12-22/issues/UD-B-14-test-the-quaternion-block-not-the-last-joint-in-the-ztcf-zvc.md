# UD-B-14: Test the Quaternion Block, Not the Last Joint, in the ZTCF/ZVCF Redundant-Coordinate Guard

| Field                    | Value                                                                                                                                                                                         |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-14`                                                                                                                                                                                     |
| Severity                 | Medium                                                                                                                                                                                        |
| Category                 | implementation-bug                                                                                                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                                                                                          |
| Independent Verification | Not independently re-verified                                                                                                                                                                 |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models                                                                                      |
| Suggested Issue Template | Bug                                                                                                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                                                                         |
| Size                     | S                                                                                                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                                                                                                               |
| Wave                     | 2                                                                                                                                                                                             |
| Depends On               | None                                                                                                                                                                                          |
| Related                  | None                                                                                                                                                                                          |
| Shares Files With        | `UD-B-07`, `UD-R-30`                                                                                                                                                                          |
| Owner Decision Needed    | No                                                                                                                                                                                            |
| Prior Coverage           | overlaps F-UD-008 (Still present) — reported in `docs/development/adversarial-review/2026-10-16/findings/F-UD-008-*.md` with status "proposed"; the code is unchanged apart from line numbers |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                                |

## Locations

- `SPEC.md`
- `src/shared/python/engine_core/velocity_conventions.py` (lines 60)
- `src/shared/python/pose_interchange/canonical_layout.py`
- `src/shared/python/simulation_backends/ztcf_zvcf.py` (lines 324-344, 333-337, 335-337)

## Problem

For a floating-base model in the canonical layout `[x, y, z, qw, qx, qy, qz, joints...]` the configuration vector is one longer than the velocity vector. The guard that allows this decides whether the extra coordinate is "populated" by testing that the last element of `q` is not zero. The last element is a joint angle, not part of the quaternion, so a valid state whose last joint is at zero is rejected.

## Evidence

`ztcf_zvcf.py:335-337`:

```python
    canonical_redundant_coordinate = q.shape[0] == tangent.shape[
        0
    ] + 1 and not np.isclose(q[-1], 0.0)
```

Reproduction on the current checkout (`../evidence/UD-B/repro_f_ud_008.py.txt`):

```python
for last in (0.3, 0.0):
    q = np.array([0, 0, 1, 1, 0, 0, 0, last], float)       # [xyz, qw qx qy qz, joint]
    z._require_compatible_configuration_shape(q=q, tangent=np.zeros(7), tangent_name="v")
```

Output:

```text
last joint = 0.3: accepted
last joint = 0.0: PreconditionError: Precondition violation: q and v must share shape unless q has one populated canonical-v2 redundant coordinate;
```

## Why It Is Wrong

Whether a configuration is admissible cannot depend on the value of an unrelated joint coordinate. The redundant coordinate of a unit quaternion is in the quaternion block (indices 3–6 of the canonical layout).

## Impact

ZTCF/ZVCF evaluation fails for floating-base poses in which the last joint is exactly zero — a common initial or address configuration — with a message that points at vector shapes. Conversely a wrong-length vector with a non-zero last entry passes.

## Fix Specification

1. Replace the `q[-1]` test with a check on the quaternion block read from the canonical layout definition (`src/shared/python/pose_interchange/canonical_layout.py`): require `abs(norm(q[3:7]) - 1) <= 1e-6` when `q.shape[0] == tangent.shape[0] + 1`.
2. Take the indices from the layout module rather than hard-coding `3:7`.
3. Update the docstring of `_require_compatible_configuration_shape` and the error message.
4. Do not remove the guard altogether.

## Tests to Add

- `tests/unit/simulation_backends/test_ztcf_zvcf_shape_guard.py::test_accepts_floating_base_with_zero_last_joint` — parametrised over last joint in `{0.0, 0.3}`: both accepted.
- `::test_rejects_wrong_length_vector_with_nonzero_tail` — `q = [0, 0, 1, 0, 0, 0, 0, 0.3]` (zero quaternion block) with `nv = 7`: rejected.
- `::test_rejects_unnormalised_quaternion_block` — quaternion block of norm 2: rejected.

## Acceptance Criteria

- [ ] Valid floating-base states are accepted regardless of the last joint's value.
- [ ] A vector of the right length whose quaternion block is not unit-norm is rejected.
- [ ] The prior-review record F-UD-008 can be closed against the merged change.

## Size and Dependencies

S (<100 lines). No dependencies.

## Merged Report UD-R-04: Validate the Canonical-v2 Redundant Coordinate by Quaternion Norm, Not by `q[-1] != 0`

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-04)

For a floating-base state (`nq = nv + 1`) the guard accepts the shape mismatch only if the **last** element
of `q` is non-zero. The redundant coordinate is the quaternion (elements 3–6 in canonical-v2), not the last
joint. A valid state whose last joint angle is exactly zero — the neutral pose, or any trajectory sample that
crosses zero — is rejected; a wrong-length vector whose last element happens to be non-zero is accepted.

### Evidence (UD-R-04)

`ztcf_zvcf.py:333-337`:

```python
    if q.shape == tangent.shape:
        return
    canonical_redundant_coordinate = q.shape[0] == tangent.shape[
        0
    ] + 1 and not np.isclose(q[-1], 0.0)
```

Reproduction (`../evidence/UD-R/repro_f008.py.txt`; stub provider with `M = I₇`, `q = [0,0,1, 1,0,0,0, joint]`):

```
[F-UD-008] last joint = 0.3: OK, qddot shape (7,)
[F-UD-008] last joint = 0.0: PreconditionError: Precondition violation: q and v must share shape unless q has
one populated canonical-v2 redundant coordinate; got q=(8,), v=(7,)
```

### Fix Specification (UD-R-04)

1. In `_require_compatible_configuration_shape` replace the `q[-1]` expression with:

   ```python
   _QUAT_SLICE = slice(3, 7)          # canonical-v2: [x, y, z, qw, qx, qy, qz, joints...]
   _QUAT_NORM_TOL = 1e-6
   has_unit_quaternion = (
       q.shape[0] == tangent.shape[0] + 1
       and q.shape[0] >= 7
       and abs(float(np.linalg.norm(q[_QUAT_SLICE])) - 1.0) <= _QUAT_NORM_TOL
   )
   ```

   and pass `has_unit_quaternion` to `require(...)`. Define the two constants at module level.

2. Change the error text to "...unless q is a canonical-v2 floating-base configuration with a unit quaternion
   at q[3:7]".
3. Update the docstring (`:327-332`) and the `SPEC.md` §12 row through a change fragment.
4. Before merging, confirm the slice against `pose_interchange.canonical_state` (the module
   `engine_core/velocity_conventions.py:60` points to); if that module exports the layout, import the slice
   from it instead of redefining it.
5. Do not widen the guard to "any `nq == nv + 1`".

### Tests to Add (UD-R-04)

`tests/unit/simulation_backends/test_ztcf_zvcf_shape_guard.py`, stub provider `M = I`, `h = 0`:

- `test_floating_base_last_joint_zero_accepted` — `q = [0,0,1, 1,0,0,0, 0.0]`, `v = zeros(7)` → returns shape `(7,)`.
- `test_floating_base_last_joint_nonzero_accepted` — last joint `0.3`.
- `test_wrong_length_zero_vector_rejected` — `q = zeros(8)` → `PreconditionError`.
- `test_wrong_length_nonzero_tail_rejected` — `q = [0,0,0, 0,0,0,0, 0.3]` (quaternion norm 0) → `PreconditionError` (this passes the current guard).
- `test_non_unit_quaternion_rejected` — quaternion `(2,0,0,0)` → `PreconditionError`.
- `test_equal_shapes_accepted` — `nq == nv`.

### Acceptance Criteria (UD-R-04)

- [ ] `repro_f008.py` prints `OK` for both cases.
- [ ] All six tests pass; tests 1 and 4 fail on the current code.

## Reproduction Scripts

- [`repro_f_ud_008.py.txt`](../evidence/UD-B/repro_f_ud_008.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
