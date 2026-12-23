# UD-R-16: Give the Quaternion-to-Matrix Helpers One Normalisation Contract

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-R-16`                                                                       |
| Severity                 | Medium                                                                          |
| Category                 | architecture                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Not independently re-verified                                                   |
| Domain                   | [UD-R](../domains/UD-R.md) — Findings Still Open From the 2026-10-16 Review     |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | S                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 2                                                                               |
| Depends On               | None                                                                            |
| Related                  | None                                                                            |
| Shares Files With        | `UD-B-12`, `UD-O-02`, `UD-R-23`                                                 |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | F-UD-011 (Medium) — **still present**; DRY baseline grew to 5,095 entries + 604 |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Locations

- `docs/agents/shared-infrastructure.md`
- `src/shared/python/loop_nullspace/configuration_manifold.py` (lines 118, 73-81)
- `src/shared/python/motion_matching/_geodesic.py`
- `src/shared/python/spatial_algebra/pose6dof/rotations.py`

## Problem

The token-based DRY gate cannot see that twelve functions under `src` each convert a quaternion to a rotation
matrix (and 27 define an RK4 step). The copies agree on component order (all tested ones are `w, x, y, z`) but
not on what they do with a non-unit quaternion: four normalise, one raises, one returns a scaled non-rotation.

## Evidence

`../evidence/UD-R/f011_quat.py.txt`, input `q = 2·(unit quaternion)`:

```
spatial_algebra.pose6dof.rotations.quaternion_to_rotation_matrix: convention=['wxyz']; |q|=2 input: normalises
loop_nullspace.configuration_manifold._quat_to_rotation: convention=['wxyz']; |q|=2 input: NOT normalised (max dev 5.65)
pose_interchange.se3.quat_to_matrix: convention=['wxyz']; |q|=2 input: normalises
estimation.mosaic.mujoco_regressor.quat_to_matrix: convention=['wxyz']; |q|=2 input: normalises
estimation.dime_observation_factors.quaternion_to_rotation_matrix: convention=['wxyz']; |q|=2 input: raises PreconditionError
motion_matching._geodesic.quaternion_to_rotmat_series: convention=['wxyz']; |q|=2 input: normalises
```

`configuration_manifold.py:73-81`:

```python
def _quat_to_rotation(quat: Array) -> Array:
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
```

Counts: `grep` finds 12 quaternion-to-matrix definitions and 27 `rk4` definitions under `src`. The DRY gate
did not finish within 110 s here and its result is not quoted.

Refutation attempt: the non-normalising helper has one call site (`configuration_manifold.py:118`) fed by the
manifold's own state, which is kept unit by its retraction; no wrong result was produced through it. The
hazard is drift (a quaternion after many `retract` calls, or a caller passing a measured quaternion).

## Why It Is Wrong

`R(q)` built from the polynomial formula is orthonormal only for `‖q‖ = 1`; for `‖q‖ = s` the result is not a
rotation (the off-diagonal terms scale with `s²` while the `1 −` terms do not). Three behaviours for one
mathematical function is the "duplicate implementations that disagree" case of the shared brief.

## Impact

Latent: a non-unit quaternion yields a non-orthonormal "rotation" in `loop_nullspace`, an exception in DIME
factors, and silent normalisation elsewhere.

## Fix Specification

1. Pick `src/shared/python/spatial_algebra/pose6dof/rotations.py::quaternion_to_rotation_matrix` as the single
   implementation (it is the shared-algebra home). Document its contract: input `(w, x, y, z)`; raises
   `ValueError` when `‖q‖ < 1e-12`; normalises otherwise.
2. Replace the bodies of `loop_nullspace/configuration_manifold._quat_to_rotation`,
   `pose_interchange/se3.quat_to_matrix` and `estimation/mosaic/mujoco_regressor.quat_to_matrix` with a call
   to it (keep the local names as thin wrappers so call sites do not change). Leave
   `dime_observation_factors.quaternion_to_rotation_matrix` strict, but implement it as "check
   `|‖q‖ − 1| ≤ tol`, then delegate".
3. The batched helper in `motion_matching/_geodesic.py` stays (it is vectorised) but gets a test tying it to
   the scalar one.
4. RK4 duplicates: out of scope for this PR; list the 27 definitions in the PR description
   (`grep -rn "def .*rk4" src --include="*.py"`), do not refactor them here.
5. Add the shared helper to `docs/agents/shared-infrastructure.md` if it is not listed.

## Tests to Add

`tests/unit/spatial_algebra/test_quaternion_to_matrix_single_contract.py`: for 50 seeded random quaternions
scaled by `{0.5, 1, 2}`, every wrapper listed above returns the same matrix as the shared helper
(`atol=1e-12`), the matrix satisfies `RᵀR = I` (`atol=1e-12`) and `det R = 1`; the DIME variant raises for
scale ≠ 1; the batched `_geodesic` helper matches row by row.

## Acceptance Criteria

- [ ] `f011_quat.py` prints "normalises" for every non-strict helper.
- [ ] The contract test passes.

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`f011_quat.py.txt`](../evidence/UD-R/f011_quat.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
