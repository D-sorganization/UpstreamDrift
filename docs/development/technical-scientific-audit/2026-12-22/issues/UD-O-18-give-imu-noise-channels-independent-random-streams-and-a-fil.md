# UD-O-18: Give IMU Noise Channels Independent Random Streams and a Filter Whose Cut-Off Is the Declared One

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-18`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | numerical-method                                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Not independently re-verified                                                                |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Physics                                                                                      |
| Suggested Labels         | `physics`, `needs-triage`                                                                    |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | None                                                                                         |
| Shares Files With        | None                                                                                         |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Locations

- `src/robotics/sensing/force_torque_sensor.py`
- `src/robotics/sensing/imu_sensor.py` (lines 104-111, 151-160)
- `src/robotics/sensing/noise_models.py` (lines 121-122, 199-201, 490-491)

## Problem

1. With a seed set (the reproducible, tested configuration) the accelerometer and gyroscope noise models are
   built from the same seed, and within each model the bias random walk and the white noise also share it.
   The accelerometer and gyroscope white-noise sequences are therefore the same random numbers scaled by
   their standard deviations — correlation exactly +1.
2. `BrownianNoise` keeps a single scalar bias and draws one scalar increment per call, so the "bias drift" is
   identical on the x, y and z axes.
3. The band-limiting filter cascades `order` identical first-order stages, each designed (with a backward-Euler
   coefficient) for the declared cut-off. The cascade's −3 dB point is far below the declared
   `cutoff_frequency` (default order 2).

## Evidence

`imu_sensor.py:151-160`:

```python
        return CompositeNoise(
            models=[
                BrownianNoise(
                    drift_rate=bias_drift,
                    max_bias=noise_std * 10,
                    seed=self._config.seed,
                ),
                GaussianNoise(std=noise_std, seed=self._config.seed),
            ]
        )
```

`noise_models.py:121-122`: `drift = self._rng.normal(0, self.drift_rate)` /
`self._current_bias += drift` (`_current_bias: float`).
`noise_models.py:199-201`: `dt = 1.0 / self.sample_rate`; `tau = 1.0 / (2 * np.pi * self.cutoff_frequency)`;
`self._alpha = dt / (tau + dt)`.

Reproduction `../evidence/UD-O/imu_repro.py.txt` (seed 123, 4000 samples, zero true signal; filter declared at 100 Hz,
sampled at 1 kHz):

```
axis 0: corr(accel noise, gyro noise) = +1.000000; std ratio = 10.000 (config ratio 0.01/0.001 = 10)
axis 1: corr(accel noise, gyro noise) = +1.000000; std ratio = 10.000 (config ratio 0.01/0.001 = 10)
axis 2: corr(accel noise, gyro noise) = +1.000000; std ratio = 10.000 (config ratio 0.01/0.001 = 10)
order=1: gain at declared cutoff 100 Hz = 0.623 (-4.11 dB); measured -3 dB point ~ 80.0 Hz
order=2: gain at declared cutoff 100 Hz = 0.388 (-8.22 dB); measured -3 dB point ~ 50.0 Hz
order=4: gain at declared cutoff 100 Hz = 0.151 (-16.43 dB); measured -3 dB point ~ 33.3 Hz
```

## Why It Is Wrong

Accelerometer and gyroscope noise in a MEMS IMU are modelled as independent processes on each of six axes
(IEEE Std 952 / Allan-variance model: independent white noise plus independent bias random walks per axis).
Perfectly correlated noise makes any fusion filter evaluated on this data look better or worse than reality
because the cross-covariance it assumes zero is in fact maximal. A filter documented as "Sensor bandwidth
[Hz]" must have |H| = 1/√2 at that frequency; N cascaded identical first-order sections have their −3 dB point
at `f_c·sqrt(2^{1/N} − 1)` (0.64 f_c for N = 2) before discretisation error.

## Impact

State-estimation experiments, sim-to-real noise studies and any Monte-Carlo analysis run on seeded IMU data
use physically impossible noise statistics; the effective sensor bandwidth is half the configured value at
the default order.

## Fix Specification

1. In `IMUSensor.__init__` derive independent child seeds:
   `children = np.random.SeedSequence(self._config.seed).spawn(4)` (accel bias, accel white, gyro bias, gyro
   white) and pass `np.random.default_rng(child)` objects into the noise models. Extend `GaussianNoise` and
   `BrownianNoise` with an optional `rng: np.random.Generator | None` argument (keeps the `seed` argument for
   backward compatibility; `rng` wins). Apply the same change to `create_realistic_sensor_noise`
   (`noise_models.py:490-491`) and to `force_torque_sensor.py` if it follows the same pattern.
2. `BrownianNoise.apply`: hold `_current_bias` as an array shaped like the signal (initialised on first call
   from `initial_bias`), draw `self._rng.normal(0, self.drift_rate, signal.shape)`. Make the increment scale
   with the sample interval: accept `dt` (or `sample_rate`) and use `drift_rate * sqrt(dt)` with `drift_rate`
   documented in unit/√s; if `dt` is not supplied keep the present per-call meaning and document it.
3. Replace the cascade in `BandwidthLimitedNoise` with a Butterworth low-pass of the requested order:
   `sos = scipy.signal.butter(order, cutoff_frequency, fs=sample_rate, output="sos")`, filter sample-by-sample
   with `scipy.signal.sosfilt(sos, x[None, :], axis=0, zi=self._zi)` keeping `zi` per channel, initialised with
   `sosfilt_zi(sos) * x0`. Validate `cutoff_frequency < sample_rate / 2`.
4. Changing the noise realisation changes seeded outputs: update any golden values in tests in the same PR and
   note it in the change fragment. Do not keep the correlated behaviour behind a default flag.

## Tests to Add

`tests/robotics/test_imu_noise_statistics.py`:

- `test_accel_and_gyro_noise_uncorrelated`: 20 000 samples, seed 123 → `|corr| < 0.03` on each axis
  (3σ ≈ 0.021 for independent streams).
- `test_axes_uncorrelated` (white noise and bias increments).
- `test_bias_and_white_noise_uncorrelated`.
- `test_seeded_sensor_is_reproducible` (two sensors with the same seed give identical readings).
- `test_filter_gain_at_cutoff`: orders 1, 2, 4; sine at `f_c` → amplitude ratio `0.7071 ± 0.01`.
- `test_white_noise_std_after_filter`: output variance equals input variance × noise-equivalent-bandwidth
  ratio from `scipy.signal.sosfreqz` (±5 %).

## Acceptance Criteria

- [ ] `imu_repro.py` prints |corr| < 0.05 and −3.0 ± 0.1 dB at the declared cut-off for every order.

## Size and Dependencies

M. Independent.

## Reproduction Scripts

- [`imu_repro.py.txt`](../evidence/UD-O/imu_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
