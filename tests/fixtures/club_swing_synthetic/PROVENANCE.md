# Synthetic Club-Swing Fixture Provenance (#16772)

This directory documents the club-swing `.mat` pair that tests load in place
of the unattributed `club_swing_dataset` payloads removed under #16532. It is
synthetic, not measured data. Do not use it as a scientific reference.

The pair is generated, not committed: the dataset denylist gate
(`scripts/check_dataset_denylist.py`, #16461) rejects tracked `.mat`
payloads. Tests call `write_fixture(tmp_path)`, and the hashes below pin the
exact bytes it writes.

| Field | Value |
|---|---|
| Source | Synthetic, generated analytically; no capture or third-party data |
| Licence | MIT, the repository licence (`LICENSE`) |
| Generation script | `tests/fixtures/club_swing_synthetic/generate_fixture.py` |
| Seed | `16772` (`numpy.random.default_rng`), 0.1 mm Gaussian marker noise |
| Schema | Raw `data.*` / `params.*` and resampled `Time`, `MH`, `MH_R`, as in `src/shared/python/motion_matching/loaders/matlab_dataset.py` |
| Kinematics | Planar club rotation `theta(t) = 2.5 * tanh(t / 0.1)` rad about a pivot at 1.5 m; grip radius 0.70 m, clubface radius 1.80 m; 240 Hz, `t` from -0.30 s to 0.10 s, impact at `t = 0` |
| Impact clubface speed | 45.0 m/s analytic |

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `SYN_driver.mat` | 20584 | `4f3491f8e0e8b65144a06d69468a7b62ccc7c4535d8ecab9be93a9aae23222ae` |
| `SYN_driver_targetKinematics.mat` | 10392 | `d374f01f7991b091a12b0670ba8049e13f8a38d2eaf39b92a08d5f80c478fad9` |

Write a copy with `python3 -m tests.fixtures.club_swing_synthetic.generate_fixture OUT_DIR`.
The MAT header text is pinned, so the bytes are reproducible;
`tests/unit/repo_hygiene/test_club_swing_synthetic_fixtures_16772.py` checks
the hashes above and the 100 KB size budget.
