# UD-B-07: Scale the Identity-Residual Tolerances in the Affine ZTCF/ZVCF Decomposition

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-07`                                                                                                |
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
| Shares Files With        | `UD-B-14`, `UD-R-30`                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Locations

- `src/engines/physics_engines/pinocchio/python/pinocchio_closed_loop_zvcf.py` (lines 166)
- `src/shared/python/simulation_backends/constrained_ztcf_zvcf.py` (lines 382-385, 91)
- `src/shared/python/simulation_backends/ztcf_zvcf.py` (lines 738-764)
- `src/shared/python/simulation_backends/zvcf_v2.py` (lines 196, 196-205)

## Problem

`decompose_affine_constrained` (and `decompose_affine_unconstrained`, which delegates to it) verifies six algebraic identities by comparing the infinity norm of each residual with a fixed absolute limit of 1e-13 (1e-14 for symmetry of `H`). The residuals are dimensional and scale with `1/M`: for a model whose smallest generalised inertia is 1e-3 kg·m^2 the entries of `H = M^-1 - G J M^-1` are of order 1e3, so double-precision rounding alone is about 2e-13. Well-posed, well-conditioned problems at realistic body-model scales are rejected with `ZvcfContractError`.

## Evidence

`constrained_ztcf_zvcf.py:382-385`:

```python
    _check_residual(jac @ velocity, "J v")
    _check_residual(h - h.T, "symmetry", 1e-14)
    _check_residual(jac @ h, "J H")
    _check_residual(h @ mass @ h - h, "H M H")
```

`zvcf_v2.py:196`, `:203-205`:

```python
def check_identity_residual(residual: Any, name: str, limit: float = 1e-13) -> None:
    ...
    arr = np.asarray(residual, dtype=float)
    if arr.size and (not np.isfinite(arr).all() or np.linalg.norm(arr, np.inf) > limit):
        raise ZvcfContractError(f"{name} residual exceeds {limit}")
```

Reproduction (`../evidence/UD-B/check_affine_tolerances.py.txt`): 200 random symmetric positive-definite mass matrices (n = 8) with eigenvalues log-uniform in the stated range, a random 2x8 closure Jacobian, and a velocity projected twice onto the null space of J so that `J v` is at rounding level:

```python
Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
M = Q @ np.diag(np.exp(rng.uniform(np.log(lo), np.log(hi), n))) @ Q.T; M = 0.5*(M + M.T)
J = rng.normal(size=(m, n))
v = rng.normal(size=n)*vscale; v = v - np.linalg.pinv(J) @ (J @ v); v = v - np.linalg.pinv(J) @ (J @ v)
decompose_affine_constrained(q=..., v=v, tau=..., operators=AffineOperators(M, np.eye(n), J), ...)
```

Output:

```text
inertias 0.5..5 kg m^2, v~1 rad/s: 0/200 well-posed SPD problems rejected  {}
inertias 1e-3..10 kg m^2 (club/hand + torso), v~10 rad/s: 199/200 well-posed SPD problems rejected  {'symmetry residual exceeds 1e-14': 191, 'drift closure residual exceeds 1e-13': 5, 'H M H residual exceeds 1e-13': 3}
inertias 1e-4..50, v~30 rad/s: 200/200 well-posed SPD problems rejected  {'symmetry residual exceeds 1e-14': 198, 'drift closure residual exceeds 1e-13': 2}
--- unconstrained tree (decompose_affine_unconstrained), n = 8
inertias 0.5..5: 0/200 rejected {}
inertias 1e-3..10: 198/200 rejected {'H M H residual exceeds 1e-13': 196, 'static affine residual exceeds 1e-13': 2}
inertias 1e-4..50: 198/200 rejected {'H M H residual exceeds 1e-13': 198}
```

Refutation attempt: with inertias of order one the function accepts every case, so the rejections are a scaling effect and not an error in the algebra; the one check in the same function that is scaled (`"affine"`, line 394-398, `1e-13 * max(1, |full|)`) never fires.

## Why It Is Wrong

A floating-point identity `A = B` can only be tested relative to the size of the terms: the attainable residual is of order `u * kappa * |A|` with `u = 1.1e-16`. An absolute bound is a statement about units; 1e-14 in units of 1/(kg·m^2) is unattainable when `|H|` is 1e3. A mass-matrix condition number of 1e4 (hand or club segment against trunk) is ordinary for a human-plus-club model.

## Impact

The Pinocchio closed-loop ZVCF adapter (`pinocchio_closed_loop_zvcf.py:166`) and any caller of the unconstrained helper will fail on realistic full-body models with a contract error that reads as a modelling fault, or will appear to work only for toy models. The risk on the other side is that someone later widens the absolute constants until tests pass, which would make the gate meaningless for small-inertia models and still wrong in principle.

## Fix Specification

1. Change `check_identity_residual` to accept a `scale` argument and test `norm(residual, inf) <= rtol * max(scale, tiny)` with `rtol = 1e-9` (the value `affine_counterfactuals` in the same module already uses for `ztcf + zvcf == full`).
2. Supply the natural scale at each call site in `decompose_affine_constrained`: symmetry → `norm(h, inf)`; `J H` → `norm(jac, inf) * norm(h, inf)`; `H M H` → `norm(h, inf)`; `J v` → `norm(jac, inf) * norm(velocity, inf)` (keep an absolute floor so that an all-zero velocity passes); drift closure → `norm(jac, inf) * norm(drift, inf) + norm(curve, inf)`; control closure → `norm(jac, inf) * norm(response, inf)`; static affine → `norm(preserved, inf)`.
3. Apply the same treatment to the absolute `1e-12` asymmetry test on `M` at `constrained_ztcf_zvcf.py:91` (`<= 1e-12 * norm(M, inf)`).
4. This is a correction of the test's dimensional basis, not a loosening to make CI pass, but the repository rule on tolerance changes applies: record the measurements above on the tracking issue and add the `Tolerance-Change-Evidence: #N — <numbers>` commit trailer.
5. Do not simply raise the absolute constants.

## Tests to Add

- `tests/unit/simulation_backends/test_affine_decomposition_scaling.py::test_accepts_well_posed_problem_at_small_inertia_scale` — the generator above with eigenvalues in [1e-3, 10], seed 0, 200 cases: no `ZvcfContractError`.
- `::test_invariant_under_unit_rescaling` — scale `M`, `bias`, `tau` by 1e-6 (and by 1e6): the function still accepts and the returned accelerations are unchanged to 1e-9 relative.
- `::test_still_rejects_real_violation` — perturb `H` by an asymmetric relative 1e-6 (inject via a mass matrix with relative asymmetry 1e-6): rejected; velocity with `J v` of relative size 1e-6: rejected.

## Acceptance Criteria

- [ ] Zero rejections for well-posed random problems with inertia eigenvalues spanning 1e-4 to 50.
- [ ] Acceptance is invariant to a uniform rescaling of mass and force units.
- [ ] Genuine violations at relative 1e-6 are still rejected.
- [ ] Tolerance-change evidence is recorded as the repository policy requires.

## Size and Dependencies

S–M (about 100 lines with tests). No dependencies.

## Reproduction Scripts

- [`check_affine_tolerances.py.txt`](../evidence/UD-B/check_affine_tolerances.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
