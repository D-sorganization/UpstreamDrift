# UD-O-01: Make the iLQR Backward Pass Differentiate the Cost It Actually Evaluates

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-01`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | numerical-method                                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Confirmed by independent verifier                                                            |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | `UD-O-02`                                                                                    |
| Related                  | `UD-O-07`                                                                                    |
| Shares Files With        | `UD-O-02`, `UD-O-07`                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | referenced in code as issue #7570 (gain solve only); otherwise none                          |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Compared the first-order terms used in `_backward_pass` with finite differences of the cost the class itself evaluates (12 random controls). With no reference they agree to 2e-10. With a 1-D `x_ref` the relative error is 1.10 and the cosine is −0.96, so the direction is reversed; 2-D `x_ref` 0.71, `u_ref` 0.11, linear `q, r, p` 0.58. Tracking a target of 1 over 50 steps with a 1-D reference returned `success=True`, cost 600 and final position 0; the exact optimum is 81.6. `WholeBodyMPC` returned zero control with `success=True`; `CentroidalMPC` at horizon 30 returned `success=False`. **Fix-spec correction:** the expected 91.597558 / 0.999665 come from an explicit-Euler plant. For the semi-implicit stub the specification describes, a dense QP and a Riccati recursion both give 81.597558 / 0.9996963. Lowered to Medium: the manual calls `src/research` experimental and nothing outside tests imports it.

## Locations

- `SPEC.md`
- `src/research/mpc/controller.py` (lines 430, 437-441)
- `src/research/mpc/specialized.py` (lines 379-382)

## Problem

The forward pass scores trajectories with `MPCCost.evaluate_running_cost/evaluate_terminal_cost`, which subtract
`x_ref`/`u_ref` (1-D or 2-D) and add the linear terms `q`, `r`, `p`. The backward pass uses different cost
derivatives: it ignores a 1-D (constant) `x_ref`/`u_ref` completely, ignores `q`, `r`, `p`, and takes the
terminal gradient about the origin even when a reference is set. The computed search direction is therefore the
gradient of a different problem ("drive the state to zero"). Convergence is declared when the cost stops
changing, so the solver returns `success=True` at a non-stationary point.

## Evidence

`src/research/mpc/controller.py:430`:

```python
        Vx = 2 * cost.P @ X[-1] if cost.P is not None else np.zeros(self._n_x)
```

`src/research/mpc/controller.py:437-441` (the same pattern follows for `u_err`):

```python
            x_err = X[k] - (
                cost.x_ref[k]
                if cost.x_ref is not None and cost.x_ref.ndim > 1
                else np.zeros(self._n_x)
            )
```

while the evaluated cost is (`controller.py:66-70`):

```python
        if self.x_ref is not None:
            if self.x_ref.ndim == 1:
                x_err = x - self.x_ref
            else:
                x_err = x - self.x_ref[k] if k < len(self.x_ref) else x - self.x_ref[-1]
```

`WholeBodyMPC.set_joint_targets` stores exactly the ignored 1-D form (`specialized.py:379-382`:
`x_ref = np.concatenate([target_positions, target_velocities])` … `self._cost.x_ref = x_ref`).

Reproduction `../evidence/UD-O/mpc_repro.py.txt` (double integrator, N=50, dt=0.05, Q=diag(10,1), R=0.01, P=diag(100,10),
x0=0, target q=1; reference optimum from an independent dense QP):

```
=== Case 1: constant (1-D) x_ref, as WholeBodyMPC.set_joint_targets sets it ===
repo: success=True iterations=2 cost=600.000000 final q=0.000000 max|u|=0.000e+00
exact LQR: cost=91.597558 final q=0.999665 max|u|=23.027
=== Case 2: time-varying (2-D) x_ref, as CentroidalMPC.set_gait_reference sets it ===
repo: success=True iterations=2 cost=150.486025 final q=0.410780
exact LQR: cost=91.597558 final q=0.999665
=== Case 3: WholeBodyMPC.set_joint_targets ===
repo WholeBodyMPC: success=True cost=600.0000 final q=0.000000 (target 1.0) max|u|=0.000e+00
=== Case 5: CentroidalMPC standing reference ===
repo CentroidalMPC: success=True iterations=6 cost=1957.741
  final CoM height 0.4073 m (reference 0.9); total Fz first/last = 247.3 / 144.3 N; weight m*g = 686.5 N
```

Refutation attempt: I checked whether the line search or a later iteration recovers the optimum — it does not;
with a 1-D reference the backward pass sees zero error at x=0, returns zero gains, the cost does not change and
`abs(prev_cost - cost) < tol` (`controller.py:382-386`) ends the solve after two iterations.

## Why It Is Wrong

For a cost `ℓ_k = (x−x̄_k)ᵀQ(x−x̄_k) + qᵀ(x−x̄_k) + (u−ū_k)ᵀR(u−ū_k) + rᵀ(u−ū_k)` and
`ℓ_N = (x−x̄_N)ᵀP(x−x̄_N) + pᵀ(x−x̄_N)` the iLQR derivatives are `ℓ_x = 2Q(x−x̄_k)+q`, `ℓ_u = 2R(u−ū_k)+r`,
`V_x(N) = 2P(x_N−x̄_N)+p` (Tassa, Erez & Todorov, IROS 2012, eqs. 4–5; Li & Todorov 2004). The backward pass
must use the same `x̄_k` selection rule as the cost evaluation. For a linear plant with quadratic cost one
iLQR iteration must reproduce the finite-horizon LQR solution; the repository result is 6.5× the optimal cost
in case 1.

## Impact

Every user of `ModelPredictiveController` with a non-zero reference: `WholeBodyMPC` joint targets produce zero
control; `CentroidalMPC` asked to stand lets a 70 kg CoM fall from 0.9 m to 0.41 m with total vertical force
21–36 % of body weight; both report `success=True`. Any trajectory or "benchmark" produced with these classes
is not an optimal-control result.

## Fix Specification

1. In `MPCCost` (`src/research/mpc/controller.py`) add three helpers and use them everywhere:
   `state_reference(k) -> ndarray` (returns zeros if `x_ref is None`; `x_ref` if 1-D; `x_ref[min(k, len-1)]`
   if 2-D), `control_reference(k)` (same rule for `u_ref`), and `terminal_reference()` (zeros / `x_ref` /
   `x_ref[-1]`). Rewrite `evaluate_running_cost` and `evaluate_terminal_cost` to call them so there is one
   selection rule.
2. Add `MPCCost.running_gradients(x, u, k) -> (lx, lu)` returning `2*Q@(x-xr) + (q if q is not None else 0)`
   and `2*R@(u-ur) + (r if r is not None else 0)`, and `MPCCost.terminal_gradient(x)` returning
   `2*P@(x-xT) + (p if p is not None else 0)` (zeros when `P is None`).
3. In `_backward_pass` replace line 430 with `Vx = cost.terminal_gradient(X[-1])` and replace the
   `x_err/u_err/lx/lu` block (lines 437-450) with `lx, lu = cost.running_gradients(X[k], U[k], k)`. Keep
   `lxx = 2Q`, `luu = 2R`.
4. Replace the stopping rule at lines 382-386: converge only when the step was accepted **and** either the
   relative cost decrease is below tolerance **and** `max_k ||d_k||_inf` (feed-forward term) is below
   `1e-6 * (1 + max|U|)`. A rejected line search (no alpha reduced the cost) must set
   `success=False, status="line_search_failed"` unless the feed-forward norm test already passes.
5. Symmetrise `Quu` and use Levenberg–Marquardt regularisation that increases on a failed Cholesky/line
   search (start `1e-6`, ×10 up to `1e3`) instead of the fixed `1e-6`.
6. Do not weaken or delete the existing tests; do not change the public constructor signatures.
7. Update `SPEC.md` via a change fragment (`python3 shared_scripts/changes_fragment.py new ...`).

## Tests to Add

`tests/research/test_mpc_lqr_parity.py`:

- `test_ilqr_matches_finite_horizon_lqr_constant_reference`: double integrator stub engine
  (`q⁺ = q + dt·v⁺`, `v⁺ = v + dt·u`), N=50, dt=0.05, weights above, 1-D `x_ref=[1,0]`; build the dense QP
  reference exactly as in `../evidence/UD-O/mpc_repro.py.txt`; assert `abs(cost − 91.597558) < 1e-4` and
  `abs(q_N − 0.999665) < 1e-4`.
- `test_ilqr_matches_lqr_time_varying_reference`: same with 2-D `x_ref`; same expected values.
- `test_linear_cost_terms_are_used`: set `q`, `r`, `p` non-zero and compare with the dense QP optimum
  (tolerance 1e-5 relative).
- `test_whole_body_mpc_reaches_joint_target`: `WholeBodyMPC.set_joint_targets([1.0])`, assert final q > 0.99.
- `test_centroidal_mpc_holds_height`: standing reference; assert final CoM height within 0.02 m of 0.9 m and
  mean total `F_z` within 5 % of `m·g`.
- Replace the existing backward-pass test's expected value (which re-implements `2*P@x[-1]`) with a
  finite-difference gradient of the evaluated total cost.

## Acceptance Criteria

- [ ] `mpc_repro.py` cases 1–3 report the LQR cost to 1e-4 and final q ≥ 0.999.
- [ ] Backward-pass gradient equals a central finite difference of `Σℓ_k + ℓ_N` to 1e-6 for random `x_ref`,
      `q`, `r`, `p`.
- [ ] A rejected line search can no longer produce `success=True`.
- [ ] `python3 -m ruff check .`, `ruff format --check .`, `python3 -m pytest tests/research -q` pass.

## Size and Dependencies

M. Do first; UD-O-07 builds on the same file.

## Reproduction Scripts

- [`mpc_repro.py.txt`](../evidence/UD-O/mpc_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
