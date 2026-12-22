# UD-N-08: Replace the Tautological Contraction "Verifier" With an Estimator That Takes a System

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-08`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | validation-gap                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Not independently re-verified                                                                                    |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Bug                                                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                                                            |
| Size                     | M                                                                                                                |
| Suggested Assignee       | Low-level agent                                                                                                  |
| Wave                     | 2                                                                                                                |
| Depends On               | None                                                                                                             |
| Related                  | None                                                                                                             |
| Shares Files With        | `UD-N-04`, `UD-N-09`                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `SPEC.md` (lines 1396-1399)
- `docs/help/analysis_tools_api.md` (lines 251-252)
- `src/api/routes/analysis_tools.py` (lines 229-247)
- `src/config/registry_exclusions.yaml` (lines 16-20, 18-19)
- `src/tools/contraction/verifier.py` (lines 119-120, 36-59, 47-48, 90)
- `tests/unit/tools/test_contraction_tool.py` (lines 19-27)

## Problem

`ContractionVerifier` is described (class docstring, API docstring, help page, registry) as estimating a
contraction rate "from nearby deterministic rollouts" / "of trajectory data". It accepts no system, model
or trajectory. Its only "flow" is the hard-coded `exp(−decay_rate·t)·δ₀`, where `decay_rate` is the
caller's input. It then fits the slope of `log‖δ(t)‖` and returns… `decay_rate`. `is_contracting` is always
`True` because a non-positive `decay_rate` is rejected at construction. The REST endpoint
`/analysis/tools/contraction/estimate` returns this to clients as an analysis result.

## Evidence

`verifier.py:119-120`:

```python
    def _flow(self, initial_delta: FloatArray, time_value: float) -> FloatArray:
        return np.exp(-self.decay_rate * time_value) * initial_delta
```

`verifier.py:47-48` `if decay_rate <= 0.0: raise ValueError("decay_rate must be positive")`; `:90` `is_contracting=estimated_rate > 0.0`.
`docs/help/analysis_tools_api.md:251-252`: "`/analysis/tools/contraction/estimate` estimates a local contraction rate from nearby deterministic rollouts".
`registry_exclusions.yaml:18-19`: "Headless research CLI … for contraction/Floquet analysis of trajectory data".
Reproduction (`../evidence/UD-N/t3_contraction_dir.py.txt`):

```
decay_rate=0.01: estimated_rate=0.010000 is_contracting=True
decay_rate=1.0: estimated_rate=1.000000 is_contracting=True
decay_rate=7.5: estimated_rate=7.500000 is_contracting=True
decay_rate=123.0: estimated_rate=123.000000 is_contracting=True
constructor params: ['self', 'decay_rate', 'dimension', 'horizon', 'n_steps', 'seed']
expanding system rejected at construction: decay_rate must be positive
```

The unit test asserts `1.6 < estimated_rate < 1.9` for `decay_rate=1.75` (`test_contraction_tool.py:19-27`): it can only fail if `np.polyfit` breaks.

## Why It Is Wrong

Contraction analysis (Lohmiller and Slotine, "On contraction analysis for non-linear systems", Automatica 1998) concerns a given vector field `ẋ = f(x, t)`: the system is contracting with rate λ if the symmetric
part of `∂f/∂x` (in some metric) is uniformly ≤ −λ, equivalently nearby trajectories of _that system_
converge at rate λ. A tool that never evaluates `f` or any trajectory cannot estimate or verify anything
about a model; it certifies whatever number it is given.

## Impact

A user or agent calling the endpoint or CLI receives `{"estimated_rate": k, "is_contracting": true}` for
any `k` they typed, presented as analysis parity with AffineDrift (`SPEC.md:1396-1399`, entry dated 2026-06-14). No
golf model result depends on it, which is why this is Medium rather than High.

## Fix Specification

1. Add a pure function `estimate_rate_from_rollouts(times, reference, perturbed) -> ContractionResult` in `verifier.py`: inputs are `(n,)` times and two `(n, d)` state trajectories of the same system from nearby initial states; compute `δ(t) = perturbed − reference`, fit the least-squares slope of `log‖δ(t)‖` vs `t` over samples with `‖δ‖ > 1e-12·‖δ(0)‖`, return `estimated_rate = −slope` (signed), `is_contracting = estimated_rate > 0`, plus `r_squared` of the fit and `n_used`. Raise `ValueError` for shape mismatch, non-finite data, fewer than 3 usable samples, or `‖δ(0)‖ == 0`.
2. Change `ContractionVerifier.__init__` to take `flow: Callable[[FloatArray, float], FloatArray] | None = None` and `system_matrix: ArrayLike | None = None` (exactly one required). With `system_matrix=A` use `scipy.linalg.expm(A t)`; keep a classmethod `ContractionVerifier.linear_decay(decay_rate, dimension)` that builds `A = −decay_rate·I` and allow any finite `decay_rate` (negative = expanding). `verify()` then calls `estimate_rate_from_rollouts` for each random direction and reports mean, min and max over trials (min is the conservative rate).
3. CLI: `measure` gains `--npz PATH` (keys `time`, `reference`, `perturbed`) and `--matrix-npy PATH`; keep `--decay-rate` but print `"source": "synthetic_linear_decay"` in the JSON.
4. API: extend `ContractionEstimateRequest` with optional `system_matrix: list[list[float]]` or `times/reference/perturbed`; when only `decay_rate` is given return the result with `"source": "synthetic_linear_decay"` and a `"note"` that no model was analysed. Remove `gt=0.0` on `decay_rate`.
5. Update `docs/help/analysis_tools_api.md`, the registry exclusion reason and the tool's module docstring to say exactly what each mode analyses.
6. Do not delete the endpoint silently; keep the response keys `estimated_rate`, `is_contracting`, `n_trials`, `perturbation_scale`, `horizon` for compatibility.

## Tests to Add

`tests/unit/tools/test_contraction_tool.py`:

- `test_expanding_linear_system_is_not_contracting` — `A = diag(+0.5, −1)`: `is_contracting` is `False` for the mean over random directions at horizon 5 s (rate → −0.5).
- `test_rate_matches_slowest_eigenvalue_at_long_horizon` — `A = diag(−1, −3)`, horizon 10 s: min-over-trials rate within 5 % of 1.0.
- `test_rollout_estimator_recovers_known_rate` — synthetic `δ(t) = δ₀ e^{−2t}` on a non-trivial reference trajectory: rate = 2.0 ± 1e-6.
- `test_synthetic_mode_is_labelled` — API/CLI output contains `"source": "synthetic_linear_decay"` when only `decay_rate` is supplied.

## Acceptance Criteria

- [ ] The tool can return `is_contracting: false`.
- [ ] A result produced without a system/trajectory is labelled synthetic in CLI and API output.
- [ ] Documentation describes inputs truthfully; `grep -n "trajectory data" src/config/registry_exclusions.yaml` matches actual capability.

## Size and Dependencies

M (≈200 lines with tests). Independent.

## Reproduction Scripts

- [`t3_contraction_dir.py.txt`](../evidence/UD-N/t3_contraction_dir.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
