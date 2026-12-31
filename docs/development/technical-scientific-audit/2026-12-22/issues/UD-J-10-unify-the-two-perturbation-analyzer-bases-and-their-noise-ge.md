# UD-J-10: Unify the Two Perturbation Analyzer Bases and Their Noise Generators

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-10`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | implementation-bug                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Not independently re-verified                                                                           |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Bug                                                                                                     |
| Suggested Labels         | `bug`, `needs-triage`                                                                                   |
| Size                     | M                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | `UD-J-02`, `UD-J-03`                                                                                    |
| Shares Files With        | `UD-E-10`, `UD-J-02`, `UD-J-03`, `UD-J-11`                                                              |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Locations

- `src/engines/physics_engines/drake/python/perturbation/analyzer.py` (lines 39)
- `src/shared/python/pendulum_simulator/perturbation_analysis.py` (lines 195, 83-85)
- `src/shared/python/perturbation/analyzer_base.py` (lines 12-14)
- `src/shared/python/perturbation/cross_engine_runner.py` (lines 3)
- `src/shared/python/perturbation/noise.py` (lines 52-60)
- `src/shared/python/perturbation/perturbation_base.py` (lines 705-755, 720-721)

## Problem

There are two `PerturbationAnalyzerBase` classes. Drake uses `perturbation/analyzer_base.py`, whose noise comes
from `pendulum_simulator.perturbation_analysis`; MuJoCo, Pinocchio, MyoSuite and OpenSim use
`perturbation/perturbation_base.py` with `perturbation/noise.py`. The first path validates `perturb_mode` and
then ignores it (always additive); the two pink-noise generators consume the random stream differently, so
the same seed gives different perturbations. The cross-engine runner nevertheless states that it runs
"identical perturbation analyses" and that "All noise logic lives in the shared `perturbation` package".

## Evidence

`pendulum_simulator/perturbation_analysis.py:195` and `:232`:

```python
    perturb_mode : str â€" perturbation mode (currently only 'additive' is used)
...
        perturbed = [c + noise[idx + i] for i, c in enumerate(joint_coeffs)]
```

`pendulum_simulator/perturbation_analysis.py:83-85` (an extra draw that `perturbation/noise.py:52-60` does
not make):

```python
    elif noise_type == "pink":
        # Pink noise (1/f): filter white noise via cumulative sum + differentiation
        white = rng.normal(0.0, 1.0, size=n_samples)
```

`../evidence/UD-J/run.sh.txt r02_perturbation.py`, same coefficients, amplitude 0.1, seed 7:

```
mode=additive        drake-path=[[2.0001, 1.0299, 0.4726], [0.9109, -0.5455, 0.1008]]  other-engines-path=[[2.0001, 1.0299, 0.4726], [0.9109, -0.5455, 0.1008]]
mode=multiplicative  drake-path=[[2.0001, 1.0299, 0.4726], [0.9109, -0.5455, 0.1008]]  other-engines-path=[[2.0002, 1.0299, 0.4863], [0.9109, -0.4773, 0.1802]]
mode=both            drake-path=[[2.0001, 1.0299, 0.4726], [0.9109, -0.5455, 0.1008]]  other-engines-path=[[2.0004, 1.0597, 0.4589], [0.8219, -0.5227, 0.081]]
noise=pink   pendulum_simulator.generate_noise=[ 0.0155  0.1357 -0.1335 -0.1456  0.0432  0.0308]  perturbation.noise.generate_noise=[ 0.0071  0.0413  0.1227  0.0518 -0.109  -0.1708]  identical=False
```

("drake-path" is `perturb_torque_coeffs` as imported by `analyzer_base.py`; "other-engines-path" is
`perturbation_base._perturb_coeffs`.)
Refutation attempt: for `white`/`additive` (the defaults) the two paths agree exactly, so default
cross-engine runs are comparable; the divergence needs a non-default `perturb_mode` or `noise_type="pink"`.

## Why It Is Wrong

A cross-engine comparison is meaningful only if every engine receives the same disturbance realisation. With
`perturb_mode="multiplicative"` Drake receives additive noise of the same amplitude (for a coefficient of 0.5
and amplitude 0.1 that is twice the multiplicative perturbation; for a coefficient of 20 it is 20 times
smaller), so differences attributed to the engine are differences in the experiment.

## Impact

`CrossEngineRunner.run_all` and `rank_engines` when Drake is included with non-default mode or pink noise;
any Drake perturbation study that requests multiplicative noise silently gets additive noise.

## Fix Specification

1. Make `perturbation/perturbation_base.py` the single implementation. In `analyzer_base.py` replace the
   import of `perturb_torque_coeffs` by `from src.shared.python.perturbation.perturbation_base import
_perturb_coeffs` (rename it to public `perturb_coefficients` and keep `_perturb_coeffs` as an alias).
2. In `pendulum_simulator/perturbation_analysis.py` make `generate_noise` and `perturb_torque_coeffs` thin
   wrappers that delegate to `perturbation.noise.generate_noise` and `perturb_coefficients` (the docstring at
   `perturbation_base.py:720-721` mentions a circular import: import inside the function body to avoid it).
   Remove the unused `white` draw.
3. Port the features that only `analyzer_base.py` has (failure records, `min_success_rate`,
   `_handle_partial_results`) into `perturbation_base.PerturbationAnalyzerBase`, then make
   `analyzer_base.PerturbationAnalyzerBase` a subclass alias emitting `DeprecationWarning`, and switch the
   Drake analyzer (`src/engines/physics_engines/drake/python/perturbation/analyzer.py:39`) to the unified base.
4. Note in the changelog fragment that pink-noise realisations of the pendulum/Drake path change for a given
   seed.
5. Correct `cross_engine_runner.py:3` only after steps 1–3 make it true.

## Tests to Add

`tests/unit/perturbation/test_noise_single_source.py`:

- `test_pendulum_and_shared_noise_identical` for white, pink, brown, seeds 0–4 (`array_equal`).
- `test_perturb_mode_honoured_on_drake_base`: multiplicative result equals `c * (1 + n)` elementwise.
- `test_cross_engine_same_seed_same_coefficients`: two toy analyzers on the two (now unified) bases produce
  identical perturbed coefficients for every mode and colour.

## Acceptance Criteria

- [ ] One noise generator and one coefficient-perturbation function in the repository.
- [ ] `perturb_mode` changes the Drake-path result.
- [ ] Same seed gives identical coefficients on every engine analyzer.

## Size and Dependencies

M–L (about 400 lines; split: PR 1 = steps 1–2 and tests, PR 2 = step 3). UD-J-02 and UD-J-03 should be
implemented on the unified base.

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
