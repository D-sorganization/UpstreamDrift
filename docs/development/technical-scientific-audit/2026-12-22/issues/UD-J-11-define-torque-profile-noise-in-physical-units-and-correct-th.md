# UD-J-11: Define Torque-Profile Noise in Physical Units and Correct the Colour and Mode Semantics

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-11`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | scientific-accuracy                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Not independently re-verified                                                                           |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Physics                                                                                                 |
| Suggested Labels         | `physics`, `needs-triage`                                                                               |
| Size                     | M                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | `UD-J-10`                                                                                               |
| Related                  | None                                                                                                    |
| Shares Files With        | `UD-J-02`, `UD-J-03`, `UD-J-10`                                                                         |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Locations

- `src/shared/python/perturbation/disturbance.py`
- `src/shared/python/perturbation/noise.py` (lines 52-73)
- `src/shared/python/perturbation/perturbation_base.py` (lines 714-718)

## Problem

The disturbance is added to the polynomial coefficients of the torque profile. (a) The same amplitude is added
to `c₀` (N·m), `c₁` (N·m/s), `c₂` (N·m/s²), so the torque disturbance grows with time and depends on the time
unit and on the profile duration. (b) "Pink" and "brown" noise are generated along the flattened coefficient
index, which correlates the coefficients of one joint with those of the next and has no relation to a temporal
spectrum; each draw is rescaled to sample SD = amplitude, so `noise_amplitude` is not the SD of any
coefficient. (c) Mode `"both"` is documented as "additive then multiplicative" with independent
perturbations, but the code uses one sample for both terms: `c(1 + n) + n`.

## Evidence

`perturbation_base.py:714-718` and `:749-751`:

```python
    Each coefficient is independently perturbed according to *perturb_mode*:
    ...
    * ``'both'``            — additive then multiplicative
...
            perturbed = [
                c * (1.0 + chunk[i]) + chunk[i] for i, c in enumerate(joint_coeffs)
            ]
```

`../evidence/UD-J/run.sh.txt r12_coeff_noise.py` (two joints, quadratic profiles, amplitude 0.1, 4000 seeds):

```
white SD per coefficient = [0.099 0.101 0.099 0.098 0.101 0.1  ]
      SD of joint-1 torque disturbance at t=0.25 s: 0.1026 N m   (at t=0: 0.0992)
      SD of joint-1 torque disturbance at t=2.00 s: 0.4534 N m   (at t=0: 0.0992)
brown SD per coefficient = [0.153 0.199 0.219 0.231 0.24  0.254]
      corr(joint1 c2, joint2 c0) = +0.86   corr(joint1 c0, joint2 c2) = +0.60   per-draw sample SD: min=0.1000 max=0.1000
      SD of joint-1 torque disturbance at t=2.00 s: 1.3482 N m   (at t=0: 0.1529)
pink  corr(joint1 c2, joint2 c0) = +0.48
```

Refutation attempt: `perturbation/disturbance.py` (read in full) implements correct time-domain white,
band-limited and pink disturbances with declared spectral densities for the canonical-trial path, so the
project already has the right model; the legacy coefficient path does not use it.

## Why It Is Wrong

Noise colour is a property of the power spectrum over time (`S(f) ∝ 1/f`, `1/f²`); a random walk over
"coefficient 2 of joint 1 → coefficient 0 of joint 2" is an arbitrary cross-joint correlation determined by
list order. Adding one number to quantities of different dimension is not unit-consistent: rescaling time
from seconds to milliseconds changes the disturbance. `(c(1+n₁)) + n₂` with independent `n₁, n₂` has variance
`(c² + 1)σ²`; the code's `c + (c+1)n` has variance `(c+1)²σ²` and vanishes for `c = −1`.

## Impact

Every legacy Monte-Carlo perturbation result with `noise_type` pink or brown, mode `"both"`, or profiles of
degree ≥ 1; comparisons between swings of different duration (the same amplitude is a 4.5 times larger torque
disturbance at 2 s than at 0 s).

## Fix Specification

1. Add `perturbation/torque_noise.py::sample_torque_disturbance(n_joints, times, sigma_nm, colour, seed)`
   that returns a time series per joint from `perturbation/disturbance.py` generators (independent streams
   per joint via `np.random.SeedSequence(seed).spawn(n_joints)`), with `sigma_nm` in N·m.
2. Add `fit_polynomial_perturbation(times, disturbance, degree)` (least squares in the normalised time
   `s = t / T`) and convert back to coefficients of `t` so the existing coefficient interface is kept. The
   coefficient perturbation is then the polynomial projection of a physical torque disturbance.
3. In `_perturb_coeffs` keep the present behaviour only under `noise_model="coefficient_legacy"`; make
   `noise_model="torque_time_series"` the default in `PerturbationConfig`, and add a field `duration_s`
   (profile duration; `PerturbationConfig` has none today) that is required for that model (raise
   `ValueError` if it is `None`).
4. Under the legacy model, reject `noise_type != "white"` with an error that names the new model.
5. Mode `"both"`: draw two independent vectors (`seed` and `seed + 2**31`) and apply
   `c * (1 + n_mult) + n_add`; update the docstring to that formula.
6. Document in `PerturbationConfig` the unit of `noise_amplitude` under each model.

## Tests to Add

`tests/unit/perturbation/test_torque_noise_model.py`:

- `test_torque_disturbance_sd_is_time_uniform`: SD of the reconstructed disturbance at `t = 0` and `t = T`
  within 15 % of `sigma_nm` over 2000 seeds (white, before projection).
- `test_joints_are_independent`: `|corr| < 0.08` between joints for all colours, 4000 seeds.
- `test_time_unit_invariance`: same result for `times` in seconds and in milliseconds (coefficients rescaled).
- `test_both_mode_variance`: for `c = −1`, variance of the perturbed coefficient is `2σ²` within 10 %.
- `test_legacy_coloured_noise_rejected`.

## Acceptance Criteria

- [ ] `noise_amplitude` has a stated physical unit and the torque disturbance SD does not grow with time.
- [ ] No correlation between joints is introduced by the noise colour.
- [ ] `"both"` matches its docstring.

## Size and Dependencies

M (about 300 lines). After UD-J-10 (single implementation).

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
