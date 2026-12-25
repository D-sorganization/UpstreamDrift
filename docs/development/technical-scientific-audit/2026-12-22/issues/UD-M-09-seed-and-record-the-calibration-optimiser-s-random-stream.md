# UD-M-09: Seed and Record the Calibration Optimiser's Random Stream

| Field                    | Value                                                                                     |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-09`                                                                                 |
| Severity                 | Low                                                                                       |
| Category                 | numerical-method                                                                          |
| Auditor Confidence       | Confirmed-Reproduced                                                                      |
| Independent Verification | Not independently re-verified                                                             |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V |
| Suggested Issue Template | Physics                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                 |
| Size                     | S                                                                                         |
| Suggested Assignee       | Low-level agent                                                                           |
| Wave                     | 3                                                                                         |
| Depends On               | None                                                                                      |
| Related                  | None                                                                                      |
| Shares Files With        | None                                                                                      |
| Owner Decision Needed    | No                                                                                        |
| Prior Coverage           | None.                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                            |

## Locations

- `src/bunkershot3d/calibration/calibrate_all.py` (lines 97-119)
- `src/bunkershot3d/calibration/optimizer.py` (lines 182-191, 184-191)
- `src/bunkershot3d/provenance/rng.py` (lines 5-11)
- `src/bunkershot3d/study/rng.py` (lines 129)
- `src/bunkershot3d/study/sensitivity.py`

## Problem

`CalibrationOptimizer.optimize` calls SciPy's `differential_evolution` without a `seed`, so each call
draws from fresh OS entropy, and the calibration file written by `calibrate_backend` records no seed.
It is the only unseeded draw found in the package, whose own policy requires the entropy to be recorded.

## Evidence

`optimizer.py:182-191`:

```python
        # differential_evolution is a stochastic population-based method
        # suitable for noisy granular simulations.
        res = differential_evolution(
            self._objective,
            self.bounds,  # type: ignore[arg-type]
            strategy="best1bin",
            maxiter=50,
            popsize=5,
            tol=0.01,
        )
```

Policy (`src/bunkershot3d/provenance/rng.py:5-11`): "Draw 128 bits of entropy ... Record `SeedSequence.entropy` **and**
`numpy.__version__` ... Never call `numpy.random.seed` -- global state is not recordable."

Reproduction (`../evidence/UD-M/repro_unseeded_de.py.txt`):

```python
for i in range(4):
    out = CalibrationOptimizer(AngleOfReposeExperiment(backend="mock")).optimize()
    print(i, repr(out["friction_coefficient"]), repr(out["error"]))
```

```text
0 0.4999999962192234 8.233500414614444e-15
1 0.49999999501738446 1.4300039390051276e-14
2 0.49999999512133575 1.3709586371824764e-14
3 0.5000000000000007 2.0194839173657902e-28
```

## Why It Is Wrong

Identical inputs give different outputs, and the provenance block written at `calibrate_all.py:105-118`
cannot say which stream produced the file. On the smooth analytical mock the spread is 5e-9; the code
comment says the method was chosen for "noisy granular simulations", where the spread would be whatever
the noise allows. Bit-level reproducibility is a stated requirement of the package.

## Impact

Small today, because only the mock path can complete (UD-M-02). It becomes a real reproducibility gap the
day a backend experiment exists, and it already makes the written `sand_<backend>.yaml` differ between
runs in its last digits.

## Fix Specification

1. Give `CalibrationOptimizer.__init__` a keyword `seed: int | SeedRecord | None = None` and store
   `self.seed_record = new_seed_record(seed)`, using `new_seed_record` and `SeedRecord` from
   `bunkershot3d.study.rng` (`study/rng.py:129`; `study/sensitivity.py` uses the same helper). There is a
   second, different `SeedRecord` in `src/bunkershot3d/provenance/rng.py`; do not mix them.
2. In `optimize()` pass `seed=self.seed_record.generator()` to `differential_evolution`. Build the generator
   inside `optimize()`, not in `__init__`, so two calls on one optimiser agree. The keyword must be `seed`:
   the lock file pins SciPy 1.13.1, which has no `rng` keyword.
3. Leave the returned dict (`dict[str, float]`) unchanged.
4. In `calibrate_backend` keep the two optimisers in variables and write
   `"rng": {"angle_of_repose": aor_opt.seed_record.to_dict(), "shear_cell": shear_opt.seed_record.to_dict()}`
   into the `provenance` block (entropy and NumPy version). Add an optional `seed` parameter that is passed
   to both.

## Tests to Add

- `test_same_seed_same_calibration`: two `optimize()` calls with one seed return bit-identical dicts.
- `test_calibration_file_records_the_seed`: the YAML `provenance` block contains the entropy.

## Acceptance Criteria

- [ ] Four `optimize()` calls with one seed return four identical dicts.
- [ ] No `scipy.optimize` stochastic call in `src/bunkershot3d` is unseeded.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`repro_unseeded_de.py.txt`](../evidence/UD-M/repro_unseeded_de.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
