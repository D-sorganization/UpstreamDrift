# UD-O-06: Do Not Emit "PINN Residuals" From an Untrained Random Network in the Motion-Matching Report

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-06`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | validation-gap                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                         |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)                         |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | M                                                                                            |
| Suggested Assignee       | Senior agent or interactive session                                                          |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | `UD-B-09`, `UD-G-12`, `UD-I-21`                                                              |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none (wired by #11028 per `docs/spec/CHANGELOG_ARCHIVE.md:4850-4862`)                        |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Confirmed: the shadow report is on by default, no training or weight loading exists in the package, phases come from frame fractions, and `physics_loss` penalises any energy change. The metadata is returned to API clients (`motion_pipeline/api.py:147`). Without JAX the solver reported `peak_residuals` of exactly 0.0 for every phase, with no sign that no model ran. **Refuted:** the claim that JAX installations report random numbers. With JAX 0.12.2 / Equinox 0.13.8 and with 0.4.38 / 0.11.10, the network's forward pass raises `TypeError`, because Equinox passes `key` to the bare `jax.nn.relu` layer. The solver catches this at debug level and returns `shadow_report: None`, which also loses the valid rigid-body torques. The realistic symptom is therefore zeros or nothing. The proposed fix still applies, since it removes this path. Medium: misleading metadata, with no effect on the match itself.

## Locations

- `docs/development/org01_capability_baseline/inventory-simulation-3.md` (lines 25)
- `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py` (lines 519-528, 65)
- `src/shared/python/physics_informed/loss.py` (lines 122-125)
- `src/shared/python/physics_informed/mode.py`
- `src/shared/python/physics_informed/shadow_model.py`

## Problem

`PinocchioInverseDynMatchingSolver` (default `enable_shadow=True`) attaches a `shadow_report` to every result.
Its `peak_residuals` are produced by a freshly constructed `MlpResidual` with random initial weights
(`PRNGKey(0)`, one hidden layer of 16) — or by a function returning zeros when JAX is missing. The physics-
informed package contains no training loop and no weight-loading path (`create_model` also returns randomly
initialised networks), and `loss.py` has no caller. The report nevertheless labels these numbers as the
residual torque "the rigid-body model alone would miss", per swing phase, and the phases themselves are
assigned by frame-index fraction (first 30 % "transition", middle 40 % "impact", last 30 % "follow_through"),
not by any event detection. Separately, `physics_loss` penalises `|energy_delta|`, treating any change of
mechanical energy as non-physical.

## Evidence

`inverse_dyn_pinocchio.py:519-528`:

```python
                mlp = MlpResidual(
                    input_dim=q_all.shape[1] * 3,
                    output_dim=q_all.shape[1],
                    hidden_dims=[16],
                    key=jax.random.PRNGKey(0),
                )
            except Exception:
                mlp = _fallback_mlp  # type: ignore[assignment]

            shadow = ShadowModel(core, mlp)
```

`shadow_model.py` docstring: "Records peak residual torques per swing phase … The "residual" is the MLP output
-- what the rigid-body model alone would miss." and `_classify_phase`: `if ratio < 0.30: return
SwingPhase.TRANSITION; if ratio < 0.70: return SwingPhase.IMPACT`.

`loss.py:122-125`:

```python
    upper_violations = jnp.maximum(0.0, torques - joint_limits[:, 1])
    lower_violations = jnp.maximum(0.0, joint_limits[:, 0] - torques)
    violations = upper_violations + lower_violations
    return jnp.sum(violations) + jnp.abs(energy_delta)
```

with the docstring "Physical motion should have near-zero energy delta."

`grep -rn "physics_loss\|total_loss" src` finds no caller outside `physics_informed/`; no file in the package
calls an optimiser or deserialises weights. Not executed: JAX/Equinox are not installed in the audit
environment (in that case the code path returns zeros for `peak_residuals`, also without saying so).

## Why It Is Wrong

The output of a randomly initialised network carries no information about the modelling error of the rigid-body
dynamics; publishing its peak as a per-phase residual is a placeholder presented as a computed diagnostic.
Impact in a golf swing is an event (club–ball contact), not "the middle 40 % of frames". For an actuated
system the energy balance is `ΔE = ∫ τᵀq̇ dt + W_ext`; a golf swing raises kinetic energy by hundreds of joules
by design, so `|ΔE|` is not a physics residual — the residual is `ΔE − Σ τᵀq̇ Δt`.

## Impact

Every inverse-dynamics match result carries `metadata["shadow_report"]["peak_residuals"]` values that look like
N·m residuals but are arbitrary (and differ between machines with and without JAX: random numbers vs zeros).
Anyone reading the report, or a UI surfacing it, is misled about model fidelity. If the loss were ever used
for training as written, it would drive the model toward motions that do no work.

## Fix Specification

1. `inverse_dyn_pinocchio.py`: change the default to `enable_shadow=False`. Replace the inline `MlpResidual(...)`
   construction with an optional constructor argument `residual_model: Callable | None = None` plus
   `residual_model_provenance: dict | None` (checkpoint path, SHA-256, training-data id). When
   `residual_model is None`, emit only `peak_rigid_torques` and set `"peak_residuals": None`,
   `"residual_model": "none"`. Never substitute zeros or a random network. Remove `_fallback_mlp`.
2. Phase labelling: accept `phase_boundaries` (frame indices for top-of-backswing/impact) from the caller; if
   not supplied, report a single phase `"all"` instead of the 30/40/30 heuristic. Keep `_classify_phase` only
   behind an explicit `phase_mode="index_fraction"` argument and label the output accordingly.
3. `physics_informed/mode.py`: `create_model(PURE_AI | PINN_HYBRID)` must require either `weights_path` (load
   with `equinox.tree_deserialise_leaves`) or an explicit `allow_untrained=True`; attach
   `model.is_trained: bool` and have `ShadowModel`/`HybridPINN.predict` raise if `is_trained` is false and
   `allow_untrained` was not set.
4. `loss.py`: rename `joint_limits` → `torque_limits` (the function compares torques with it); replace the
   energy term with a work–energy residual: new signature
   `physics_loss(torques, torque_limits, energy_delta, actuator_work)` returning
   `sum(violations) + abs(energy_delta − actuator_work)`; document units (N·m and J) and that the weights carry
   the unit conversion. Update `total_loss` and the tests.
5. Update the launcher capability entries for `pinn_hybrid` to state "untrained prototype — no residual
   model shipped" (see `docs/development/org01_capability_baseline/inventory-simulation-3.md:25`), and add a
   change fragment.

## Tests to Add

- `tests/unit/motion_pipeline/test_shadow_report_truthfulness.py`:
  `test_no_residual_model_means_no_residual_numbers` (result has `peak_residuals is None`),
  `test_report_identical_with_and_without_jax` (monkeypatch the JAX import to fail),
  `test_supplied_residual_model_is_used` (stub callable returning a known vector → peak equals its max abs).
- `tests/unit/physics_informed/test_loss_energy_residual.py`: pendulum driven by a constant torque over one
  step — `energy_delta == actuator_work` → loss 0 (1e-9); passive pendulum with injected energy → loss equals
  the injected energy.
- `test_create_model_untrained_requires_opt_in`.

## Acceptance Criteria

- [ ] No code path constructs `MlpResidual` with fresh random weights for reporting.
- [ ] `shadow_report` is byte-identical with and without JAX installed when no residual model is supplied.
- [ ] `physics_loss` is zero for an energy-consistent actuated motion.

## Size and Dependencies

M. Independent. Design-manual governance: this touches a calculation pathway — run
`python3 -m scripts.check_design_manual_governance`.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
