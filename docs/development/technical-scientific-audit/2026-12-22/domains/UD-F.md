# UD-F: Simscape Multibody Models and MATLAB Analysis Code

Findings in this domain: 15 (3 High, 10 Medium, 2 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

This slice holds the original MATLAB/Simscape golf models (2D and 3D), their post-processing scripts
(ZTCF/ZVCF/DELTA tables, work, power, impulse), the 3D dataset generator, the motion-matching fitters, and
the Python `SimscapeAdapter` package. MATLAB is not installed in the audit environment, so nothing was
executed in MATLAB. Instead I (a) read the scientific kernel, (b) unzipped the 2D `.slx` archives into my
work directory and read their XML (gravity setting, kill-switch torque laws, parameter names), (c) decoded
the **committed 2D result tables** (`2D_Golf_Model/matlab/Tables/*.mat`) and re-computed the script formulas
on them in Python, and (d) drove the Python adapter with a fake MATLAB engine that mirrors the real
MATLAB function contracts read from the repository.

Headline results:

- The 2D pipeline's committed ZTCF/DELTA **shoulder and elbow angular-work columns are wrong**: the script
  dots torque with _linear_ joint velocity. The stored values reproduce `∫T·v` to 1e-15 and differ from
  `∫T·ω` by up to 70 J; the left-elbow DELTA total work has the wrong sign (UD-F-01).
- The 2D ZTCF does **not** zero the scapula torques (268 and 192 N·m stay on) while the ZVCF re-applies
  them, and the ZVCF does not carry the flexible-shaft state. In the committed tables `DELTA ≠ ZVCF`
  by 23 % (total hand force) to 150 % (shoulder force), contradicting SPEC §4 additivity at a fixed state
  and the script's own header claim (UD-F-02).
- The Python `SimscapeAdapter` live-MATLAB path cannot work against the MATLAB code in this repository
  (wrong struct fields, wrong call signature, unread workspace variable); its unit test mocks a contract
  MATLAB does not have, and the MATLAB-gated integration test points at a file that does not exist (UD-F-03).
- Without MATLAB the adapter reports a 16-joint list that does not match the model's 27 input channels
  and returns an all-zero state (UD-F-05).
- The 3D "granular" work/power/impulse function wired into `PostProcessingModule` cannot run on tables and
  defines every "total" as `x + (−x) ≡ 0` (UD-F-04).

No workflow runs MATLAB, and the tracked R2025b evidence covers only the tour-matching tests (UD-F-13),
which is why these survived.

Scope caveat: the slice has 1,241 `.m` files and 122 `.py` files. I read the scientific kernel and the
adapter package in full and swept the rest; the Coverage Ledger lists what was not examined.

## Coverage Ledger

**Read in full**

- `SPEC.md:60-89` (§4 contract); `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/MATLAB_GOLF_MODEL_GUIDE.md`
- `src/engines/simscape/`: `adapter.py`, `_simscape_io.py`, `_output.py`, `_cache.py`, `_engine_pool.py`,
  `_pool_worker.py`, `pool.py`, `_counterfactuals.py`, `force_channels.py`, `ground_contact.py`, `urdf_exchange.py`
- 2D: `MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR.m`, `run_all.m`, `Scripts/extract_ztcf_row.m`,
  `Scripts/SCRIPT_ZVCF_GENERATOR.m`, `Scripts/SCRIPT_UpdateCalcsforImpulseandWork.m`,
  `Scripts/SCRIPT_TotalWorkandPowerCalculation.m`, `Scripts/SCRIPT_QTableTimeChange.m`
- 2D model internals (unzipped copies in work dir): `GolfSwing.slx` and `GolfSwingZVCF.slx` — the
  mechanism-configuration (gravity) block, the joint block that reads the start velocity
  (`simulink/systems/system_467.xml`), the `stateflow/chart_*.xml` torque, impact and drag laws; gravity
  setting of six further `.slx` copies
- 3D: `src/scripts/MASTER_SCRIPT_ZTCF_ZVCF_PLOT_GENERATOR_3D.m`, `src/functions/calculateWorkAndImpulse3D.m`,
  `src/functions/calculateWorkPowerAndAngularImpulse3D.m`, `src/functions/runZvcfSingleTime.m`,
  `src/functions/dataset_generator/`: `calculateWorkPowerAndGranularAngularImpulse3D.m`,
  `calculateForceMoments.m`, `calculateJointPowerWork.m`, `resampleDataToFrequency.m`,
  `getPolynomialParameterInfo.m`; `src/scripts/post_processing/postprocess_golf_simlog_enhanced.m`,
  `postprocess_golf_simlog_rotmat.m`
- Motion matching: `shared/simulate_with_coefficients.m`, `shared/compute_cost.m`,
  `shared/compute_total_work.m`, `shared/private/extract_sim_out.m`, `shared/extract_golf_joint_kinematics.m`

**Swept (grep / partial read)**

- 3D `PostProcessingModule.m` (lines 255–420), `extractFromCombinedSignalBus.m` (time fallbacks, 3×3
  flattening), `option4_python_bridge/simscape_adapter.py` (call contracts), target loaders (unit handling),
  `SCRIPT_TableofValues.m`, `SCRIPT_CHPandMPPCalculation.m`, `mdl_reference/GolfSwing3D_Kinetic.mdl` (signal
  names, gravity), keyword sweep of `3D_Golf_Model/matlab/src` for `fillmissing|isnan|placeholder|rand(`
- `.github/workflows/*.yml` for MATLAB execution; `tests/engines/simscape/test_adapter.py`,
  `tests/integration/simscape/test_adapter_simulate.py`; two MATLAB tests under `tests/dataset_generator/`

**Not examined**

- `Dataset_GUI.m` (~4.7k lines), `runSimulation.m`, `extractAllSignalsFromBus.m`, all plotting scripts
  (`_BaseData/_ZTCF/_Delta/_Comparison Scripts`, `SCRIPT_AllPlots.m`), `2D_Golf_Model/matlab_optimized/**`,
  `2D_Golf_Model/python/**`, `3D_Golf_Model/python/**` (C3D readers, constants),
  `Simscape_Multibody_Models/python/*.py` (tour-fit state/checkpoints), motion-matching options 1–3 and
  `align_measured_to_model.m`, `solve_starting_pose.m`, `compute_skeleton_fk.m`, leaderboard code
- Binary content: 590 `.fig`, the 3D `.slx`, `.mat` files other than the 2D `Tables/*.mat`,
  `ModelInputs.mat` and `PolynomialInputValues.mat`
- Nothing was run in MATLAB R2025b; every MATLAB-side statement below is by reading or by Python
  re-implementation
- 3D signal names were checked against the readable snapshot `mdl_reference/GolfSwing3D_Kinetic.mdl`, not
  the binary `.slx`. The repository's native-evidence README calls that snapshot stale in at least one
  respect, so name-based statements in UD-F-09, -10 and -11 need confirmation in R2025b
- `docs/development/simscape_tour_matching/**` (outside the slice paths) was only skimmed for evidence status

**Executed checks** (scripts and outputs in
`<audit-workdir>/UD-F/`)

| Script                                                                                            | What it checks                                                                       |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `polyinfo.py`                                                                                     | `getPolynomialParameterInfo.m` grouping on `PolynomialInputValues.mat` → 27 channels |
| `dump_tables.py`, `loadtab.py`                                                                    | decode committed 2D tables (`mat-io`, private venv)                                  |
| `chk_angular_work.py`                                                                             | stored angular-work columns vs `∫T·v` vs `∫T·ω` (UD-F-01)                            |
| `chk_delta_vs_zvcf.py`, `chk_delta_vs_zvcf2.py`, `chk_shaft.py`, `chk_zvcf_torque_equals_base.py` | DELTA vs ZVCF residuals, joint torques, fixed-state check, shaft state (UD-F-02)     |
| `chk_zvcf_velocity.py`, `modelinputs.py`                                                          | zero-velocity rows; decoded `ModelInputs.mat` values (UD-F-15)                       |
| `chk_total_work_fraction.py`, `chk_fractional.py`                                                 | effect on total-work and fractional-work columns (UD-F-01, UD-F-15)                  |
| `chk_spline.py`                                                                                   | committed tables are 29-knot splines (UD-F-08)                                       |
| `repro_adapter.py`, `repro_adapter2.py`, `repro_cache.py`, `chk_cachekey.py`                      | adapter contract, pool, cache, output validation (UD-F-03, -05, -06, -07, -11)       |
| `repro_3d_formulas.py`                                                                            | numpy re-implementation of the 3D formulas (UD-F-04, -09, -13)                       |
| unzip of 8 `.slx` files into `slx2d/`                                                             | gravity, kill-switch laws, parameter names                                           |

One attempted check did not run: `pytest tests/engines/simscape/test_adapter.py -k matlab_branch` failed at
collection because `vendor/ud-tools` is not initialised in this checkout. The same behaviour was reproduced
directly instead (`repro_adapter.py`, section B).

## Verified Correct

- **ZVCF gravity matches SPEC §4.** `GolfSwingZVCF.slx` has `UniformGravity = None`; `GolfSwing.slx` has
  `Constant`, `[0 0 -9.80665] m/s^2`. Same in the `Nominal2D/` and `Model Output/` copies. The 3D model
  snapshot also uses `[0 0 -9.80665]`.
- **2D ZTCF rows are taken at the BASE state.** At all 29 sample times, joint positions agree to ≤ 7e-7
  and joint velocities to ≤ 1e-4 (table units; velocities reach 24.6) between the BASE and ZTCF tables.
- **2D ZVCF rows are zero-velocity** (the hip, torso, scapula and shoulder velocity columns are exactly 0)
  and all ten applied joint torques equal the BASE joint torques at each sample time (max difference 0.0;
  `chk_zvcf_torque_equals_base.py`).
- **`DELTA = BASE − ZTCF` holds by construction** in the committed tables (residual ≤ 3.4e-13 on forces of
  order 800 N).
- **BASE work columns are right.** They come from integrators inside the Simulink model and agree with my
  `∫T·ω` from the table (LS −43.8156 vs −43.8100 J; LE 70.2961 vs 70.2910 J).
- **2D wrist angular work is right** (uses `LeftWristGlobalAV`): stored DELTA value equals `∫T·ω` exactly.
- **3D `calculateWorkAndImpulse3D.m`** uses `cumtrapz(time, …)` with `F·v` and `T·ω` and real angular
  velocity columns (`LSAVGlobal*`, `LEAVGlobal*`).
- **3×3 flattening order** in `extractFromCombinedSignalBus.m:249-253` (`permute([3 1 2])` + `ind2sub`)
  gives `I<row><col>` correctly, consistent with `R = [[I11,I12,I13],…]` in `force_channels.py`.
- **`_counterfactuals.py` refuses instead of fabricating** (`counterfactual_capability()` returns
  `UNSUPPORTED`; `compute_zvcf_v2` raises `ZvcfUnsupportedError`), and `adapter.compute_contact_forces`
  raises `SimscapeChannelUnavailableError` rather than returning zeros.
- **Cache key and LRU mechanics**: key is dtype-normalised (float32/float64 inputs give the same key), a
  changed coefficient changes the key, non-1-D input is rejected, LRU evicts the least-recently-used entry.
- **Unit factors**: `2.23694` mph per m/s (3D scripts) and `0.44704` m/s per mph (2D impact block) are correct.
- **`option4_python_bridge/simscape_adapter.py`** calls MATLAB with the correct contract (`theta` column
  vector; reads `total_params` / `joint_names`) — the contrast case for UD-F-03.
- **27 input coordinates.** My count from `PolynomialInputValues.mat` (27 seven-coefficient channels) agrees
  with the repository's own R2025b audit ("13 physical joint blocks exposing 27 coordinates",
  `docs/development/simscape_tour_matching/native_evidence/README.md:95`).
- **Tour-matching native evidence is real.** `native_r2025b_suite.json` lists 22 tests, all passed, none
  failed; I did not re-run them.

## Prior-Review Status

The 2026-10-16 adversarial review states it did not touch this slice's MATLAB sources
(`docs/development/adversarial-review/2026-10-16/README.md:67`). Two of its findings concern files here.

| Prior ID            | Title                                                                            | Status now                                                                                           | Evidence                                                                                              |
| ------------------- | -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| F-UD-036            | Directory names with spaces under `src/engines/...` break shell tooling          | Still present — 57 directories with spaces under the slice                                           | e.g. `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/Model Output/Scripts/_ZVCF Scripts/` |
| F-UD-039            | Binary research artifacts committed without LFS                                  | Still present — 590 `.fig`, 81 `.mat`, 32 `.slx` under the slice; no `lfs` entry in `.gitattributes` | `src/engines/Simscape_Multibody_Models/2D_Golf_Model/matlab/Tables/BASE.mat`                          |
| F-UD-013            | Cross-engine equivalence test contains no gate test (Simscape baseline withheld) | Not re-examined (test lives outside this slice)                                                      | `.github/workflows/cross-engine-equivalence.yml:214` still says Simscape is out of scope              |
| F-UD-008 / F-UD-028 | ZVCF/ZTCF in shared Python                                                       | Outside this slice; note UD-F-02 is the MATLAB-side counterpart                                      | —                                                                                                     |

None of the findings below duplicates a prior finding.

## Findings

| ID                                                                                             | Severity | Category            | Confidence           | Size | Title                                                                                 |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------- | -------------------- | ---- | ------------------------------------------------------------------------------------- |
| [`UD-F-01`](../issues/UD-F-01-use-angular-velocity-not-linear-velocity-for-2d-shoulder-and.md) | High     | scientific-accuracy | Confirmed-Reproduced | S    | Use Angular Velocity, Not Linear Velocity, for 2D Shoulder and Elbow Angular Work     |
| [`UD-F-02`](../issues/UD-F-02-make-the-2d-ztcf-and-zvcf-partition-the-same-torques-at-the.md)  | High     | scientific-accuracy | Confirmed-Reproduced | L    | Make the 2D ZTCF and ZVCF Partition the Same Torques at the Same State                |
| [`UD-F-03`](../issues/UD-F-03-repair-the-simscapeadapter-matlab-contract-and-make-its-test.md) | High     | implementation-bug  | Confirmed-Reproduced | M    | Repair the SimscapeAdapter MATLAB Contract and Make Its Tests Able to Fail            |
| [`UD-F-04`](../issues/UD-F-04-rewrite-or-remove-the-3d-granular-work-power-impulse-functio.md) | Medium   | implementation-bug  | Confirmed-Reproduced | M    | Rewrite or Remove the 3D Granular Work/Power/Impulse Function                         |
| [`UD-F-05`](../issues/UD-F-05-stop-reporting-invented-joint-metadata-and-zero-state-when-m.md) | Medium   | validation-gap      | Confirmed-Reproduced | M    | Stop Reporting Invented Joint Metadata and Zero State When MATLAB Is Absent           |
| [`UD-F-06`](../issues/UD-F-06-give-each-pool-worker-its-own-engine-or-serialise-calls-on-t.md) | Medium   | architecture        | Confirmed-Reproduced | M    | Give Each Pool Worker Its Own Engine or Serialise Calls on the Shared One             |
| [`UD-F-07`](../issues/UD-F-07-key-the-result-cache-on-model-identity-and-make-opts-usable.md)  | Medium   | implementation-bug  | Confirmed-Reproduced | S    | Key the Result Cache on Model Identity and Make `opts` Usable                         |
| [`UD-F-08`](../issues/UD-F-08-keep-native-resolution-in-the-2d-base-table-and-state-the-re.md) | Medium   | numerical-method    | Confirmed-Reproduced | M    | Keep Native Resolution in the 2D BASE Table and State the Real Sampling of ZTCF/DELTA |
| [`UD-F-09`](../issues/UD-F-09-correct-the-3d-hand-angular-power-and-angular-impulse-functi.md) | Medium   | scientific-accuracy | Confirmed-Reproduced | S    | Correct the 3D Hand Angular Power and Angular Impulse Function                        |
| [`UD-F-10`](../issues/UD-F-10-mark-the-3d-ztcf-zvcf-pipeline-as-not-runnable-or-supply-its.md) | Medium   | docs-vs-code        | Confirmed-By-Reading | S    | Mark the 3D ZTCF/ZVCF Pipeline as Not Runnable, or Supply Its Missing Parts           |
| [`UD-F-11`](../issues/UD-F-11-record-the-regulariser-actually-used-and-reject-non-finite-s.md) | Medium   | docs-vs-code        | Confirmed-Reproduced | M    | Record the Regulariser Actually Used and Reject Non-Finite Simulation Output          |
| [`UD-F-12`](../issues/UD-F-12-remove-silent-substitutes-from-the-3d-dataset-post-processin.md) | Medium   | implementation-bug  | Confirmed-By-Reading | M    | Remove Silent Substitutes From the 3D Dataset Post-Processing Helpers                 |
| [`UD-F-13`](../issues/UD-F-13-run-the-matlab-tests-somewhere-and-record-the-evidence.md)       | Medium   | validation-gap      | Confirmed-By-Reading | M    | Run the MATLAB Tests Somewhere and Record the Evidence                                |
| [`UD-F-14`](../issues/UD-F-14-fix-the-derivative-and-the-summed-peak-power-in-postprocessi.md) | Low      | numerical-method    | Confirmed-Reproduced | S    | Fix the Derivative and the Summed Peak Power in `PostProcessingModule`                |
| [`UD-F-15`](../issues/UD-F-15-fix-three-small-latent-defects-in-the-2d-scripts.md)             | Low      | implementation-bug  | Confirmed-Reproduced | S    | Fix Three Small Latent Defects in the 2D Scripts                                      |

## Open Questions

1. **Scapula torques: applied or passive?** The base model's block comment says the scapulae are
   deliberately excluded from the kill switch. Should SPEC §4's "applied torque" include a
   position-spring-plus-damper scapula law? UD-F-02's fix depends on the answer.
2. **Damping inside the joint torque.** For every other joint, the ZTCF sets both `Killswitch` and
   `KillDamp` to 0, so the velocity-proportional damper term is classed as control. Under SPEC §4 the
   velocity-dependent terms belong to the drift. Which is intended?
3. **Right-elbow angular velocity column.** The committed tables have `LeftElbowGlobalAV` but I found no
   `RightElbowGlobalAV`; a `RightShoulderGlobalAV` appears in the right-elbow group. Is the right-elbow
   angular velocity logged under another name, or is the model's log bus mislabelled?
4. **Right wrist in the ZVCF.** `SCRIPT_ZVCF_GENERATOR.m` sets positions for nine joints but clears a
   `RWristPosition` it never assigns; the 2D chain is closed through the club. Is the right-wrist angle
   meant to be solved by the loop closure? (Not verified without MATLAB.)
5. **Rotation convention of the logged 3×3 matrices.** `force_channels.py` assumes local→world
   (`v_world = R @ v_local`). The Simscape Transform Sensor's rotation output convention should be
   confirmed in R2025b on one known pose; I could not verify it by reading.
6. **Joint count.** Is 27 (seven-coefficient channels, including three translation channels and two
   forearm channels) the intended optimisation dimension, and where does the guide's `N=23` come from?
7. **Units of segment parameters in `ModelInputs.mat`.** Lengths look like inches (12/14/15, radius 2.5)
   and masses like kilograms (5/5/25/20). A 5 kg forearm and a 250 g clubhead on a 1.0 m shaft are not
   typical anthropometric/club values; are they placeholders?
8. **Status of the 3D ZTCF/ZVCF models.** Do `GolfSwing3D_KineticallyDriven.slx` and
   `GolfSwing3D_ZVCF.slx` exist outside the repository, or is the 3D counterfactual pipeline abandoned?

---

`<audit-workdir>` was a temporary directory. Only the scripts and output that an issue cites were kept; they are in [evidence/UD-F](../evidence/UD-F/).
