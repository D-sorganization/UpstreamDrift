# UD-M: BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V

Findings in this domain: 12 (1 High, 6 Medium, 5 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

BunkerShot3D is unusually candid about what it has not measured: the launch model, the sand constants and
every F1 result are labelled uncalibrated or `BEYOND_VALIDATION` in code, and the shipped NASA-STD-7009B
validation level is 0 of 4. Those honest labels are **not** reported as findings. What this audit found
instead are places where the code does not do what its own text says:

- The F1 (plane-strain MPM) "exact momentum ledger" misses the impulse applied by the particle push-out
  backstop. In the repository's own F1 test scenario that is 18–20 % of the ledger (31–33 % of the
  streamwise component); in the repository's own closure test, rerun at club-like speed, the sand gains
  46 % more momentum than the ledger charges to the club.
- The "real MuJoCo" angle-of-repose experiment returns a hard-coded 30.0° for every friction coefficient,
  and its only test accepts any value in [5, 50].
- The credibility ledger raises "validation" from 0 to the threshold of 3 as soon as five measurement
  records are _filed_; no model-versus-measurement comparison is formed, and the first step is premised on
  a prediction (angle of repose) the package's own F1 experiment refuses to give.
- F1 enforces a plane-strain friction angle of 31.94° when handed 34° (documented in two modules, denied
  in the constitutive docstring, never corrected in any shipped path), so the F0/F1 cross-tier check
  compares two different materials.
- The accelerated-mass factors that set the ball-launch denominator are transcribed numbers with no code
  that regenerates them.

Twelve findings: 3 High, 4 Medium, 5 Low. Sixteen check scripts were run; all live in
`<audit-workdir>/UD-M/`, each with its captured output
in `out_<script>.txt` beside it. The slice was finished by a second auditor after an interruption; every
cited source line was reopened, and every script except `repro_shot_dt.py` was rerun with matching output
(wall-clock times and the unseeded optimiser's last digits aside).

**Environment note for anyone re-running the scripts.** `import src` fails in this checkout because the
`vendor/ud-tools` submodule is not initialised (`src/__init__.py:137` raises `ImportError`). The audit is
read-only, so every script starts with `import ud_boot`, a shim in the work directory that registers
`src`, `src.shared`, `src.shared.python` and `src.shared.python.physics` as bare namespace packages
(retired `logging_pkg` resolves from the sibling `<checkouts>/Tools` checkout). `structlog`, `pydantic`,
`h5py` and `simpleeval` were installed with `pip install --target ./extra_pkgs` inside the work directory;
the shared venv was not modified. (`hypothesis`, `sortedcontainers` and `attrs` were added there for
`check_transfer_counts.py`.) `bunkershot3d` itself is imported unmodified.
The first runs of this slice (01:35–01:37 UTC) were made without `PYTHONDONTWRITEBYTECODE` and left
git-ignored `__pycache__/*.pyc` files under `src/bunkershot3d/`; they were not removed. `git status` is clean.

## Coverage Ledger

**Read in full**

- `src/bunkershot3d/solvers/mpm/{constitutive,grid,step,contact,body,solver,state}.py`
- `src/bunkershot3d/solvers/{drft,coefficients,structural,envelope,shot}.py`
- `src/bunkershot3d/vandv/{gci,convergence,studies,credibility,validation,ledger,roadmap,budget,measurement,measurement_intake}.py`
- `src/bunkershot3d/metrics/accelerated_mass.py`
- `src/bunkershot3d/calibration/{angle_of_repose,drained_shear_cell,calibrate_all}.py`
- `src/tools/bunker_shot_gui/{flight,flight_metrics,crosstier_run}.py`, `src/tools/{iron_ground_contact,iron_divot_report}.py`
- `src/config/bunkershot3d_qualification.json` (parsed), `tests/config/bunkershot3d_qualification/test_bunkershot3d_qualification_ledger.py` (gate tests)

**Read in part (line ranges)**

- `solvers/mpm/limit_states.py` 1–260; `solvers/mpm/ball.py` 1–120; `solvers/mpm/envelope.py` 1–140; `solvers/mpm/wholeshot.py` 1–75
- `calibration/f1_shear_cell.py` 1–330; `calibration/f1_continuum.py` 1–150, 340–530; `calibration/f1_repose.py` 1–110; `calibration/optimizer.py` 60–195
- `ball/splash.py` 1–268, 866–1185; `metrics/energy.py` 1–120; `metrics/divot.py` 255–290
- `provenance/hashing.py` 160–240; `study/sensitivity.py` 262–296, 431–478; `backends/mpm/driver.py` 1–80
- `tools/bunker_shot_gui/agreement.py` 28–52; `tools/bunker_shot_gui/uncertainty.py` 1–60
- `study/rng.py` 40–145; `ball/qualification_fit.py` 495–540; `docs/bunkershot3d/{calibration,validation-roadmap}.md`
  (first 75 lines); the `#8659` and `#8733` entries of `docs/spec/CHANGELOG_ARCHIVE.md`
- Tests read to judge whether they can fail: `tests/bunkershot3d/solvers/mpm/{test_solver.py 1–110, 395–430; test_multibody_contact.py 268–350}`, `tests/bunkershot3d/vandv/{test_gci.py 105–135, 255–300; test_validation.py 100–170; test_validation_ledger.py 86–110, 240–360, 505–535}`, `tests/bunkershot3d/solvers/test_coefficients.py 155–180`, `tests/bunkershot3d/test_angle_of_repose_calibration.py` (all), `tests/bunkershot3d/metrics/test_accelerated_mass_8659.py 43–215`

**Swept (targeted grep only)**

- `backends/stability.py` (Rayleigh, Hertz-overlap and Courant formulas), `provenance/rng.py`, `sand/{presets,packing,moisture,provenance}.py`, `solvers/mpm/verification.py`, `solvers/mpm/order_of_accuracy.py`
- Whole slice for `9.81`, unseeded RNG calls, `push_out`, `drucker_prager_alpha`, `calibrated_continuum`, `F1_ENTRAINMENT_FACTOR_BOUNDS`, GCI consumers

**Not examined**

- `geometry/**`, `fields/**`, `io/schema.py`, `domain/**`, `kinematics/**`, `postproc/**`, `units.py`, `config.py`
- `solvers/{protocol,elements,capability,launch_handoff_trace}.py`; `solvers/mpm/{ballreach,ejection_verification}.py`; bodies of `verification.py`, `order_of_accuracy.py`
- `vandv/{conservation,cases,band,reference_data}.py`
- `ball/{qualification,pipeline,regimes,lie,rig_capability}.py` and `ball/qualification_fit.py` outside the lines above
- `metrics/{trace,spanwise,forgiveness,realism_diagnostics,playability,loads,matched_camera_verification,bounce_map}.py` and most of `divot.py`
- `study/{surrogate,design_space,comparison,optimisation,ranking,morris}.py`
- `backends/{chrono,liggghts}/driver.py`, `backends/{packing,run_provenance,prescribed_motion}.py`
- Most of `src/tools/bunker_shot_gui/` (`model`, `crosstier`, `shot3d`, `bridge`, `sandvolume`, `field`, `traces`, `outcomes`, `objective`), `src/tools/terrain_engine/`
- `src/shared/python/physics/divot_model.py`, the heuristic that `iron_divot_report.py` exports (outside this slice)
- GPU/CPU backend parity: no GPU path was found in the files read; not investigated further
- Provenance hashing beyond the canonical-JSON encoder (`provenance/{manifest,hashing}` callers)

**Executed checks** (all in the work directory, venv Python, `timeout` ≤ 280 s)

| Script                                         | What it checks                                                               | Result                                                                               |
| ---------------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `repro_dp_alpha.py`                            | Mobilised in-plane friction angle of `project_to_yield_surface`              | 34° in → 31.944° enforced; `sin φ/√2` restores 34° (UD-M-04)                         |
| `repro_pushout.py`                             | Momentum applied by `RigidSection.push_out` vs the contact ledger            | 18.1 % (dx 4 mm), 19.8 % (dx 3 mm) outside the ledger (UD-M-01)                      |
| `repro_pushout_closure.py`                     | Sand momentum change vs ledger, free walls, nothing patched                  | closes to 4e-15 at 2 m/s; 45.6 % unaccounted at 11 m/s (UD-M-01)                     |
| `repro_pushout_closure_attributed.py`          | Same march with `push_out` wrapped to sum `m·Δv`                             | the 45.6 % residual equals the push-out impulse to 1e-13 (UD-M-01)                   |
| `repro_repose.py`, `repro_repose_consumers.py` | `_mujoco_angle_of_repose` at friction 0.1/0.5/0.9 and its callers            | 30.000° three times; `calibrate()` returns 0.1 (UD-M-02)                             |
| `check_repose_test_case.py`                    | The exact call made by the only test of that path                            | returns the 30.0 fallback, so the test passes on it (UD-M-02)                        |
| `repro_ledger.py`                              | Credibility levels for empty and populated registers                         | validation 0 → 1 → 3 with no comparison (UD-M-03)                                    |
| `repro_f1_windows.py`                          | F1 force and torque averaging windows; particle Courant number               | torque window 385 µs vs force 203 µs, −12.5 vs −16.4 N (UD-M-07); Courant 0.032      |
| `repro_gci.py`                                 | GCI on convergent, divergent, p = 12 and p = 0.2 triplets                    | divergent triplet returns `u_h` = 3.3e-2 (UD-M-08)                                   |
| `repro_gci_in_repo.py`                         | The repository's own F1 temporal and column studies                          | the 4-transit study diverges and still prints `GCI=141.197% (u_h=3.922)` (UD-M-08)   |
| `repro_shot_dt.py`                             | Temporal convergence of `simulate_shot` (5 step sizes, 6 cases)              | default step within 1.0 % — verified correct                                         |
| `check_misc.py`                                | Gravity provenance, analogue density, plate comparison                       | 9.81 recorded vs 9.80665 used; 1550 vs 1560 (UD-M-10, UD-M-11)                       |
| `repro_unseeded_de.py`                         | Four repeats of `CalibrationOptimizer.optimize()`                            | four distinct answers (UD-M-09)                                                      |
| `repro_one_sigma.py`                           | `validate()` at \|E\| = 1.5 `u_val`                                          | prints "a real model error has been detected" beside `U = 2 u_val` > \|E\| (UD-M-12) |
| `check_transfer_counts.py`                     | \|E\|/`u_val` per stroke in the repository's transfer-qualification fixtures | 9.47 (biased), at most 0.45 (default): UD-M-12's fix changes no existing expectation |

## Verified Correct

- **F1 return mapping lands on the yield surface.** On every yielded state returned by
  `project_to_yield_surface` the yield function is ≤ 6e-11 Pa-scale residual (`repro_dp_alpha.py`), and
  with `alpha = sin φ/√2` the mobilised angle equals the input to 1e-14 — the map itself is right; only
  the slope it is handed is questionable (UD-M-04).
- **Quadratic B-spline weights/gradients, APIC `D_p = dx²/4`, affine reconstruction and the angular-momentum
  formula** (`grid.py`), Hencky energy and stress, `F ← (I + dt ∇v)F`, Hardin–Richart constants (3230/6908
  kPa, offsets 2.97/2.17), Jaky `K0`, p-wave CFL step — by reading and hand derivation.
- **F0 shot time step is adequate.** `simulate_shot` at the default 2.5e-4 s differs from a 16× finer step
  by at most 0.69 % in impulse, 0.99 % in head-speed loss and 1.01 % in maximum sole depth over firm/fluffy
  sand, 12 and 25 m/s, 3° and 6° attack; convergence is monotone and first order (`repro_shot_dt.py`).
- **F1 CFL.** In the 12 m/s test march the fastest particle moves at 1.01× body speed and the particle
  Courant number is 0.032; the step is governed by the elastic wave speed, so not checking particle speed
  is harmless here (`repro_f1_windows.py`).
- **GCI base procedure.** A manufactured second-order triplet returns p = 2.000 and GCI = 1.238 %, the
  Celik et al. (2008) value; the shipped cylinder study is tested against a closed form
  (`tests/bunkershot3d/vandv/test_gci.py:277`, `test_the_gci_actually_bounds_the_error_it_estimates`).
  `UncertaintyTerm.from_gci` refuses divergent studies.
- **V&V 20 plate comparison is formed honestly**: S = 2.127, D = 2.02 N/cm³, `u_input` = 0.278, reported
  noise-limited/indeterminate, never as validation (`check_misc.py`).
- **Shipped credibility state**: empty register → validation 0 (`repro_ledger.py`); synthetic fixtures
  cannot carry values (`measurement.py:173-179`).
- **`CalibrationOptimizer.check_sensitivity`** does catch a flat objective and raises
  `InertParameterError` (`repro_repose_consumers.py`), which is what stops UD-M-02 reaching a written
  calibration file.
- **Sobol estimators** are the Saltelli (2010) first-order and Jansen (1999) total-order forms
  (`study/sensitivity.py:266-294`); the DEM **Rayleigh time** is the standard
  `π R √(ρ/G)/(0.1631ν + 0.8766)` (`backends/stability.py:165-179`) — by reading.
- **Iron ground-contact chronology** (`src/tools/iron_ground_contact.py`): the zero crossing is the exact
  linear interpolant, tangency is not counted as penetration, and the pre-ball duration is clipped at ball
  contact; `iron_divot_report.py` only validates and re-exports a result it labels
  `uncalibrated_heuristic` — by reading.
- **RNG policy**: `SeedSequence` + `PCG64DXSM`, recorded entropy, no global seeding (`provenance/rng.py`).
  The only _unseeded_ draw found is UD-M-09; the Chrono, MPM-driver and angle-of-repose paths use
  `default_rng` with a fixed literal seed, which is repeatable but outside the policy's recording scheme.
- **Spin-axis convention** `(0, −1, 0)` is backspin for x-forward/z-up and matches the shared flight
  simulator's `cross(spin_axis, v)` lift direction (`ball/splash.py:941,1161`, `flight.py`).
- **Splash partition** cannot give the ball more momentum than was delivered (`splash.py:927-932`), and
  the energy partition defines a reported residual rather than absorbing it (`metrics/energy.py`).
- **3D-RFT**: orientation angles, `x1/x2/x3`, the material cubic `894μ³ − 386μ² + 89μ` and the hand-checked
  numbers (6.8 m/s crossover, 12.6 %/deg friction leverage) are self-consistent. The fitted coefficient
  table itself (`RFT_POLYNOMIAL_COEFFICIENTS`, `coefficients.py:138`) could not be checked against the
  publication offline.

## Prior-Review Status

| Prior item                                                                   | Subject                                   | Status now                                                                                                                                                                                                                                                                                                                                                                                                               | Evidence                                                                                                                     |
| ---------------------------------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| F-UD-021                                                                     | Eager import chain pulling `bunkershot3d` | **Partially fixed.** `simulation_backends/wrench_extractor.py:18-19` now imports under `TYPE_CHECKING`. `import bunkershot3d` itself still eagerly needs `structlog` (`calibration/f1_continuum.py:55`), `pydantic` (`config.py:38`), `h5py` (`io/schema.py:65`), `simpleeval` (import path not traced), the double-pendulum engine (`kinematics/coupling.py:10`) and the shared physics package (`ball/pipeline.py:44`) | Each missing package surfaced as an `ImportError` in turn while bootstrapping the scripts. Not re-measured as a module count |
| F-UD-025                                                                     | Local gravity constants                   | **Fixed for this slice** (`solvers/envelope.py:74` uses the canonical constant); a stale provenance record remains                                                                                                                                                                                                                                                                                                       | UD-M-10                                                                                                                      |
| F-UD-043                                                                     | Readiness ledgers are backlog documents   | **Still present.** All 16 queue items are `open`, `release_status` is the hand-entered string `blocked`; the gate test ties `ready` to live credibility, which UD-M-03 shows can be raised by filing records                                                                                                                                                                                                             | JSON parse; UD-M-03, UD-M-06                                                                                                 |
| 2026-10-16 README: "`vandv/gci.py` textbook-faithful"                        | GCI                                       | **Confirmed for the convergent path**; `gci.py` itself has no guard on divergence or on the observed order (only `UncertaintyTerm.from_gci` refuses divergence)                                                                                                                                                                                                                                                          | UD-M-08                                                                                                                      |
| Qualification matrix item U1 / issue #9286 (open, P0)                        | Unmatched measurement promotes validation | **Still present**, and broader than tracked                                                                                                                                                                                                                                                                                                                                                                              | UD-M-03                                                                                                                      |
| `adversarial_review_remediation_9410.md`, `adversarial_review_2026-04-22.md` | —                                         | No BunkerShot3D content found (grep)                                                                                                                                                                                                                                                                                                                                                                                     | —                                                                                                                            |

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                           |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | ------------------------------------------------------------------------------- |
| [`UD-M-01`](../issues/UD-M-01-charge-the-particle-push-out-impulse-to-the-f1-contact-ledge.md) | High     | implementation-bug  | Confirmed-Reproduced | M    | Charge the Particle Push-Out Impulse to the F1 Contact Ledger                   |
| [`UD-M-02`](../issues/UD-M-02-replace-the-angle-of-repose-real-path-that-returns-a-hard-co.md) | Medium   | validation-gap      | Confirmed-Reproduced | S    | Replace the Angle-of-Repose "Real Path" That Returns a Hard-Coded 30 Degrees    |
| [`UD-M-03`](../issues/UD-M-03-require-an-executed-comparison-before-a-measurement-raises-t.md) | Medium   | validation-gap      | Confirmed-Reproduced | M    | Require an Executed Comparison Before a Measurement Raises the Validation Level |
| [`UD-M-04`](../issues/UD-M-04-make-the-f1-cone-slope-match-the-friction-angle-it-is-given.md)  | Medium   | scientific-accuracy | Confirmed-Reproduced | M    | Make the F1 Cone Slope Match the Friction Angle It Is Given                     |
| [`UD-M-05`](../issues/UD-M-05-generate-the-f1-entrainment-bounds-from-code-instead-of-tran.md) | Medium   | validation-gap      | Confirmed-By-Reading | M    | Generate the F1 Entrainment Bounds From Code Instead of Transcribing Them       |
| [`UD-M-07`](../issues/UD-M-07-average-the-f1-torque-over-the-same-window-as-the-f1-force.md)   | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Average the F1 Torque Over the Same Window as the F1 Force                      |
| [`UD-M-08`](../issues/UD-M-08-refuse-diverging-triplets-and-bound-the-observed-order-in-th.md) | Medium   | numerical-method    | Confirmed-Reproduced | S    | Refuse Diverging Triplets and Bound the Observed Order in the GCI               |
| [`UD-M-06`](../issues/UD-M-06-stop-describing-hand-entered-credibility-levels-as-derived.md)   | Low      | docs-vs-code        | Confirmed-By-Reading | S    | Stop Describing Hand-Entered Credibility Levels as Derived                      |
| [`UD-M-09`](../issues/UD-M-09-seed-and-record-the-calibration-optimiser-s-random-stream.md)    | Low      | numerical-method    | Confirmed-Reproduced | S    | Seed and Record the Calibration Optimiser's Random Stream                       |
| [`UD-M-10`](../issues/UD-M-10-correct-the-gravity-provenance-record-that-still-says-9-81-i.md) | Low      | docs-vs-code        | Confirmed-Reproduced | S    | Correct the Gravity Provenance Record That Still Says 9.81 Is Pinned            |
| [`UD-M-11`](../issues/UD-M-11-use-the-analogue-s-own-bulk-density-in-the-documented-quikre.md) | Low      | docs-vs-code        | Confirmed-Reproduced | S    | Use the Analogue's Own Bulk Density in the Documented Quikrete Cross-Check      |
| [`UD-M-12`](../issues/UD-M-12-judge-a-detected-model-error-at-the-declared-coverage-factor.md) | Low      | scientific-accuracy | Confirmed-Reproduced | S    | Judge a Detected Model Error at the Declared Coverage Factor, Not at One Sigma  |

## Open Questions

1. **Coverage factor for the GCI.** `gci.py:331-340` converts a three-grid GCI to a standard uncertainty by
   dividing by 2. ASME V&V 20 is commonly read as recommending a smaller divisor (about 1.15) for a
   `Fs = 1.25` GCI, which would make `u_h` about 1.7 times larger. The standard was not available offline,
   so this is recorded as a question, not a finding. The text of ASME V&V 20-2009 would resolve it.
2. **Should disagreement gate the validation level?** UD-M-03 specifies that a resolved comparison is
   required; whether a resolved but large `|E|` should still buy a level is a policy decision for the
   owners (NASA-STD-7009 grades agreement; the roadmap text speaks only of resolution).
3. **How far do the entrainment bounds move?** The effect of UD-M-01 and UD-M-04 on 2.84–3.90, and hence on
   carry, was not measured: the ten F1 whole-shot marches were not rerun. The generator in UD-M-05 would
   show it.
4. **F1 slopes do not arrest** (`calibration/f1_repose.py`, documented and refused). The effect of that on
   F1 divot shape, on the moving-mass count behind UD-M-05 and on cross-tier comparisons was not assessed.
5. **Plane-strain angle of a three-dimensional tier.** The 52.5° figure in UD-M-04 is a hand derivation
   (`sin φ_ps = 2√3 sin φ/(3 − sin φ)` for a compressive-meridian cone with deviatoric flow); no 3-D tier
   exists in the repository to run it against.
6. **Published values not checked.** arXiv:1901.10667 (cited for the Quikrete density inputs, friction angle
   and 2.02 N/cm³) was not reachable from the audit environment, and neither the RFT coefficient table
   (`coefficients.py:138`) nor the material-scaling table was compared with its publication. A side-by-side
   check against the papers would settle both.
7. **`_apply_surface_friction_cutoff` takes `abs(normal_component)`** (`solvers/drft.py`). The formula
   matches the published cutoff as recalled; whether the fitted response is ever tensile over the
   orientation range, which would make the absolute value flip a sign, was not scanned.
8. **The compressive cap on elastic volumetric strain** in `constitutive.py` is described with
   critical-state wording; whether it behaves as one was not examined.
9. **Nominal carry of 1.59 m against a 12 m target** (documented in `ball/splash.py`, tracked as #9239):
   honestly reported, so not a finding, but it means the F0 launch chain is not yet usable for its stated
   purpose, and every transfer constant in it (`0.5`, `0.5`, `0.5`, `0.7`) is a placeholder.
10. **`calibrate_backend` writes `sand_<backend>.yaml` into the package's own `calibration/configs/`
    directory** (`calibrate_all.py:93-122`). Whether writing into the installed source tree is intended was
    not pursued.
11. **Not examined at all:** `geometry/`, `fields/`, `io/`, `domain/`, `kinematics/`, most of `study/`,
    `metrics/` and `ball/`, the Chrono and LIGGGHTS drivers, and most of the workbench GUI model. Findings
    in those areas should not be assumed absent.

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-M](../evidence/UD-M/).
