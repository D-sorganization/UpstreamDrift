# UD-M-03: Require an Executed Comparison Before a Measurement Raises the Validation Level

| Field                    | Value                                                                                                                                                                                                                                     |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-M-03`                                                                                                                                                                                                                                 |
| Severity                 | Medium                                                                                                                                                                                                                                    |
| Category                 | validation-gap                                                                                                                                                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                                                                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                                                                                                                                                         |
| Domain                   | [UD-M](../domains/UD-M.md) — BunkerShot3D: Granular/Sand–Club–Ball Simulation and Its V&V                                                                                                                                                 |
| Suggested Issue Template | Bug                                                                                                                                                                                                                                       |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                                                                                                                     |
| Size                     | M                                                                                                                                                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                                                                                                                                                           |
| Wave                     | 2                                                                                                                                                                                                                                         |
| Depends On               | None                                                                                                                                                                                                                                      |
| Related                  | None                                                                                                                                                                                                                                      |
| Shares Files With        | `UD-M-04`, `UD-M-06`                                                                                                                                                                                                                      |
| Owner Decision Needed    | No                                                                                                                                                                                                                                        |
| Prior Coverage           | Partially tracked. Qualification matrix item U1 / issue #9286 (open, P0) covers a record whose _conditions_ do not match its spec. This finding is wider: a perfectly matched record also raises the level, because no comparison exists. |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Filed deliberately absurd but well-formed instrument records in an in-memory register: angle of repose 0.001°, divot volume 0.001 m³ and similar. The validation level rose from 0 to 1, then 2, then 3, and met its threshold, although no model prediction was ever compared with a measurement. The ledger checks unit, sample count, uncertainty, physical bounds and provenance only, and the package's own `ValidationComparison` is not used. Rated Medium because the defect is latent: the shipped register is empty, the published score of 0 is correct, and records must name an instrument and conditions. The project already tracks part of this under issue #9286, whose entry in the qualification file says an unmatched measurement still promotes the score.

## Locations

- `docs/bunkershot3d/validation-roadmap.md`
- `src/bunkershot3d/calibration/f1_repose.py` (lines 45-46, 84-85)
- `src/bunkershot3d/vandv/ledger.py` (lines 564-578, 816-846)
- `src/bunkershot3d/vandv/roadmap.py` (lines 441-459, 83-103, 87-92)
- `tests/bunkershot3d/vandv/test_validation_ledger.py` (lines 312-317)
- `tests/config/bunkershot3d_qualification/test_bunkershot3d_qualification_ledger.py` (lines 157-180)

## Problem

`ValidationLedger.assessment` raises a credibility factor when the register contains records that satisfy
each spec's _procedural_ gate (sample count, relative uncertainty, unit, value range). It never asks
whether a simulation result was compared with the measurement, or what the comparison showed. Five filed
records lift validation from 0 to 3, the threshold, whatever their values.

## Evidence

`ledger.py:573-578` (the whole crediting rule; `satisfied` is built at `:816-822` from
`spec.is_satisfied_by(record)` alone):

```python
        level = self.held_level
        for step in self.steps:
            if step.outstanding(satisfied):
                break
            level = step.to_level
        return level
```

The acceptance text that the code does not enforce (`roadmap.py:87-92`):

```python
                "of one sand and one pour condition. The comparison is then "
                "formed under ASME V&V 20 as |E| = |S - D| against u_val, and "
                "it counts only if u_val is small enough to distinguish the "
                "model's prediction from the borrowed 34 deg it currently "
                "uses. A comparison that cannot tell those apart is "
                "noise-limited, and a noise-limited comparison carries no "
```

Reproduction (`../evidence/UD-M/repro_ledger.py.txt`; a 5° repose angle and deliberately absurd values for the others, with no
simulation result supplied anywhere):

```python
def levels(reg):
    return {a.factor.name: a.achieved_level for a in VALIDATION_LEDGER.assessment(reg)}
def rec(key, unit, value, n, u):
    return MeasurementRecord(spec_key=key, basis=MeasurementBasis.INSTRUMENT, source="lab report X",
        instrument="bench", conditions="as played", sample_count=n,
        relative_expanded_uncertainty=u, unit=unit, value=value, measured_on="2026-12-01")
print("shipped (empty) :", levels(MeasurementRegister()))
r1 = MeasurementRegister((rec("bunker_sand_angle_of_repose_deg", "deg", 5.0, 5, 0.05),))
print("repose = 5 deg  :", levels(r1))
r2 = MeasurementRegister((
    rec("bunker_sand_angle_of_repose_deg", "deg", 5.0, 5, 0.05),
    rec("bunker_sand_bulk_density_kg_m3", "kg/m^3", 1500.0, 3, 0.02),
    rec("splash_shot_divot_cast_volume_m3", "m^3", 1e-4, 10, 0.10),
    rec("clubhead_delivery_shaft_strain", "N", 9999.0, 20, 0.15),
    rec("ejecta_launch_high_speed_video", "m/s", 99.0, 10, 0.08),
))
print("five records    :", levels(r2))
```

```text
shipped (empty) : {'VERIFICATION': 2, 'VALIDATION': 0, 'INPUT_PEDIGREE': 2, 'RESULTS_UNCERTAINTY': 2, 'RESULTS_ROBUSTNESS': 1, 'USE_HISTORY': 0, 'MS_MANAGEMENT': 3, 'PEOPLE_QUALIFICATIONS': None}
repose = 5 deg  : {'VERIFICATION': 2, 'VALIDATION': 1, 'INPUT_PEDIGREE': 2, 'RESULTS_UNCERTAINTY': 2, 'RESULTS_ROBUSTNESS': 1, 'USE_HISTORY': 0, 'MS_MANAGEMENT': 3, 'PEOPLE_QUALIFICATIONS': None}
five records    : {'VERIFICATION': 2, 'VALIDATION': 3, 'INPUT_PEDIGREE': 2, 'RESULTS_UNCERTAINTY': 2, 'RESULTS_ROBUSTNESS': 1, 'USE_HISTORY': 0, 'MS_MANAGEMENT': 3, 'PEOPLE_QUALIFICATIONS': None}
```

## Why It Is Wrong

NASA-STD-7009's validation factor grades how well M&S results agree with referent data over the domain of
use; possessing referent data is a precondition, not the evidence. ASME V&V 20 likewise defines validation
through `E = S − D` and `u_val`. The ledger's own rationale says the same (`roadmap.py:448-450`: "compared
under V&V 20 with a u_val small enough for |E| to mean something"). Two further problems:

- The first step is premised on "One system-response quantity the model already predicts"
  (`roadmap.py:447`). The package's own F1 repose experiment reports that the solver does **not** predict
  it: "The slope passes **through** the model's own limit angle and keeps falling" (`f1_repose.py:45-46`),
  and the module "**raises** rather than returning a number that the stopping rule chose" (`:84-85`). F0
  is a resistive-force model with no free-surface statics, and the MuJoCo path is UD-M-02. No tier can
  supply `S`.
- The product gate (`test_release_status_tracks_live_credibility`,
  `test_bunkershot3d_qualification_ledger.py:157-180`) only forces `blocked` while the register is empty or
  a factor is below threshold, so it inherits the gap: once records are filed it no longer objects on the
  validation factor.

Today the shipped register is empty, so the published score (0) is correct. The defect is in the mechanism
that is meant to keep it correct once data arrives.

## Impact

When the first real measurements are filed — the stated next step of epic #9541 — validation will read 1,
then 3, with no simulation ever compared against them. The acceptance criterion `separate-authorities` in
`src/config/bunkershot3d_qualification.json:381-385` already cites this mechanism as `met`.

## Fix Specification

1. Add to `MeasurementSpec` a field `predictor: str | None` naming a registered callable
   (`bunkershot3d.vandv.predictors`) that returns `(simulation_value, NumericalUncertainty, u_input)` for
   the record's declared conditions. `None` means "no tier predicts this quantity".
2. Add `ValidationLedger.comparisons(register) -> Mapping[str, ValidationResult]` that, for each satisfied
   spec with a predictor, builds a `ValidationComparison` (`validation.py`) with `experiment_value =
record.value` and `u_exp = record.relative_expanded_uncertainty * |value| / 2`.
3. Change `LevelStep` crediting for `CredibilityFactor.VALIDATION`: a spec key counts toward a step only
   if its comparison exists and its `ValidationResult` is neither indeterminate (`u_val is None`) nor
   noise-limited (`|E| <= u_val`). A spec with `predictor=None` can never be credited; `assessment`
   reports "measurement on file, no prediction available". A resolved comparison whose `|E|` is large is
   still a completed comparison; report `E` and `u_val` beside the level rather than gating on agreement,
   unless the owners define an adequacy requirement (see Open Questions).
4. Set `predictor=None` for `bunker_sand_angle_of_repose_deg` until F1 arrests a slope
   (`F1AngleOfReposeExperiment` stops raising), and say so in the roadmap table.
5. Implement #9286's condition matching in the same change: structured `conditions` (dict) on spec and
   record, compared field by field.
6. Extend `test_release_status_tracks_live_credibility` to require at least one non-noise-limited
   comparison per credited validation step.
7. Three existing tests assert the present behaviour and must change with it, not be deleted:
   `test_validation_ledger.py:312-317` (`test_the_repose_measurement_lifts_validation_off_zero`), `:505-528`
   (`test_a_genuine_admissible_instrument_record_moves_the_score`) and `:666-674`
   (`test_a_loaded_synthetic_document_moves_the_score`). Give each a stub predictor, and add the
   no-comparison case beside it. Input pedigree and results uncertainty may keep the record-only rule:
   those factors grade the inputs, not agreement.
8. Update `docs/bunkershot3d/validation-roadmap.md` and regenerate its tables: "Measurements needed" becomes
   "Measurements and comparisons needed" for the validation row.

## Tests to Add

- `test_a_filed_record_without_a_comparison_does_not_raise_validation`: the `../evidence/UD-M/repro_ledger.py.txt` registers;
  assert validation stays 0.
- `test_a_noise_limited_comparison_does_not_raise_validation`: stub predictor with large `u_input`.
- `test_a_resolving_comparison_raises_validation_by_one`: stub predictor, small `u_val`.
- `test_repose_spec_has_no_predictor_while_f1_refuses`.

## Acceptance Criteria

- [ ] `../evidence/UD-M/repro_ledger.py.txt` prints `VALIDATION: 0` for all three registers.
- [ ] Every credited validation step is traceable to a `ValidationResult` object with S, D, E and `u_val`.
- [ ] No level, threshold or tolerance in `roadmap.py` is changed to make this pass.

## Size and Dependencies

M. Supersedes the narrower plan recorded for #9286. Independent of the solver findings.

## Reproduction Scripts

- [`repro_ledger.py.txt`](../evidence/UD-M/repro_ledger.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
