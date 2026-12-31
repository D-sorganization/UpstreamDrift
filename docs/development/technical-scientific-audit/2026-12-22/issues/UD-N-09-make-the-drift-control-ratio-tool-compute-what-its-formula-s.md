# UD-N-09: Make the Drift/Control Ratio Tool Compute What Its Formula States

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-09`                                                                                                        |
| Severity                 | Medium                                                                                                           |
| Category                 | docs-vs-code                                                                                                     |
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
| Shares Files With        | `UD-N-04`, `UD-N-08`                                                                                             |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Locations

- `SPEC.md` (lines 69-78)
- `docs/help/analysis_tools_api.md` (lines 247-249, 247-250)
- `src/api/routes/analysis_tools.py` (lines 209-226)
- `src/tools/drift_control/analyzer.py` (lines 108-119, 44-55, 75-94)

## Problem

`compute_ratio` is documented as `DIR(t) = ‖f(x)‖ / ‖G(x)u‖`. SPEC §4 defines `f(x)` and `G(x)u` as
**accelerations** (`f = M⁻¹(−C v − g)`, `G u = M⁻¹ τ`). The tool divides norms of **generalized forces**
(it accepts MuJoCo's `qfrc_bias` and `qfrc_actuator` directly). The two ratios differ by the action of
`M⁻¹`, which is far from a scalar for an articulated chain, and the force-space norm also mixes N and N·m
across joint types. Separately, samples with zero control are floored at `1e-12`, producing ratios of 1e12
that are then averaged into the reported mean and maximum.

## Evidence

`analyzer.py:44-55` (`_DRIFT_KEYS` includes `"qfrc_bias"` and `"f_x"`; `_CONTROL_KEYS` includes `"qfrc_actuator"` and `"g_x_u"`); `:75-76` `"""Compute DIR(t)=||f(x)||/||G(x)u|| for each sample."""`; `:93-94`:

```python
        denominator = np.maximum(control_norm, self.epsilon)
        return np.asarray(drift_norm / denominator, dtype=np.float64)
```

`docs/help/analysis_tools_api.md:247-249`: "computes the realized drift-to-input ratio, the norm of the drift generalized force divided by the norm of the control generalized force".
Reproduction (`../evidence/UD-N/t3_contraction_dir.py.txt`, 2-DOF example M = [[2.5, 0.3], [0.3, 0.05]], bias = (4.0, 0.2), τ = (1, 1)):

```
force-space ||bias||/||tau|| = 2.8320; acceleration-space ||f||/||Gu|| = 0.3224
ratio with one zero-control sample: [1.e+00 1.e+12 5.e-01] {'sample_count': 3, 'minimum': 0.5, 'maximum': 1000000000000.0, 'mean': 333333333333.8333}
```

Refutation attempts: the help page does say "generalized force", so the page and the code agree with each
other; the disagreement is with the `f(x)`/`G(x)u` notation in the code, the endpoint docstring and SPEC §4,
and with the key aliases `f_x`/`g_x_u`. No caller converts to accelerations first (grep for
`DriftControlAnalyzer` finds only the CLI and the API route).

## Why It Is Wrong

`‖M⁻¹ a‖/‖M⁻¹ b‖ ≠ ‖a‖/‖b‖` unless `M` is a multiple of the identity; in the example the two answers are
2.83 and 0.32 — opposite conclusions about whether drift or control dominates. A norm over a vector with
mixed units (N for prismatic, N·m for revolute coordinates) is not invariant to the choice of units. A
ratio with a zero denominator is undefined; replacing it by 1e12 and averaging makes the summary
meaningless (mean 3.3e11 above).

## Impact

Anyone using the CLI/endpoint to quantify "how drift-dominated is this swing" gets a number that is not the
SPEC §4 quantity and whose mean/max are destroyed by any coasting sample (e.g. the first frame of a
recording, or a passive follow-through).

## Fix Specification

1. Add an explicit `space: Literal["generalized_force", "acceleration"]` to the result and require the caller to state what the inputs are: new parameter `input_kind` on `compute_ratio_from_arrays` and the API request (`"generalized_force"` default for backward compatibility).
2. Add optional `mass_matrix` input (`(n, d, d)` or `(d, d)`): when given with force inputs, compute `f = solve(M, −bias)` and `Gu = solve(M, tau)` per sample (Cholesky; raise `ValueError` if not SPD) and report the acceleration-space ratio. NPZ key `mass_matrix` (alias `qM_dense`).
3. Rename the docstring formula: force space → `‖b(q,v)‖ / ‖τ‖` ("bias-to-actuation force ratio"); reserve `‖f(x)‖/‖G(x)u‖` for the acceleration-space result. Remove `"f_x"`/`"g_x_u"` from the force alias lists and accept them only with `input_kind="acceleration"`.
4. Zero control: return `np.inf` where `control_norm <= epsilon` and `drift_norm > epsilon`, `np.nan` where both vanish; `summarize_ratio` reports `n_undefined`, and `minimum/maximum/mean/median` over finite samples only (allow non-finite input instead of raising). Raise the default `epsilon` meaning to a relative tolerance: `epsilon · max(control_norm)`.
5. Optional `weights` (per-DOF scale, e.g. 1/N and 1/(N·m) reference values) for the force-space norm; document that without weights the force-space ratio is unit-dependent for mixed joint types.
6. Update `docs/help/analysis_tools_api.md`, the endpoint docstring and the CLI help; JSON output must include `"space"`.

## Tests to Add

`tests/unit/tools/test_drift_control_tool.py`:

- `test_acceleration_space_ratio_with_mass_matrix` — the 2-DOF example: 0.3224 (±1e-4).
- `test_force_space_ratio_is_labelled` — result/JSON has `space == "generalized_force"`.
- `test_zero_control_sample_is_undefined_not_huge` — the 3-sample example: ratio `[1, inf, 0.5]`, summary mean 0.75, `n_undefined == 1`.
- `test_identity_mass_matrix_gives_equal_ratios` — limiting case `M = I`.

## Acceptance Criteria

- [ ] No output labelled `f(x)`/`G(x)u` is computed without a mass matrix or acceleration inputs.
- [ ] Summary statistics are finite and exclude undefined samples, with their count reported.
- [ ] Help page, docstrings and SPEC §4 use the same definition.

## Size and Dependencies

M (≈180 lines with tests). Independent.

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
