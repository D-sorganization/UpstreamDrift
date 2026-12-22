# UD-K-03: Fix Tempo and Workload Scoring in the Injury Risk Scorer

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-03`                                                                                           |
| Severity                 | Medium                                                                                              |
| Category                 | implementation-bug                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Confirmed by independent verifier                                                                   |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 2                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | `UD-K-05`                                                                                           |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the scorer. A perfect 3:1 tempo adds 0 to the technique score, yet is listed as a top risk and triggers "Tempo mismatch". Workload ratios of 1.16 and 1.29 produce "Training load too low", while 0.3 and 0.5 produce no advice. Extreme inputs give category scores of 150 and 250 and an overall 105. The workspace adapter returns the same wrong advice when given valid load channels. **Correction:** the adapter passes on recommendations and raw factors, but not `top_risks`. A tempo of 3.0 also outranks a real early-extension fault in that list. **Severity lowered:** the advice is plainly wrong, but the launcher marks this capability "Library Only", there is no GUI, API route or web page for it, and the score is presented as a non-clinical heuristic.

## Locations

- `src/shared/python/injury/injury_risk.py` (lines 345-362, 349-362, 524-534)
- `src/shared/python/workspace/comparison_indicator_workspace.py` (lines 391-398)
- `tests/unit/test_injury_analysis_coverage.py` (lines 54)

## Problem

`InjuryRiskScorer` stores a raw measurement on each `RiskFactor` together with thresholds that belong to a different quantity, then re-scores the factor from those fields when it ranks risks and writes recommendations.

1. Tempo: the factor stores the tempo ratio (ideal 3.0) but the thresholds 0.5 and 1.5 are for the tempo _error_ `|tempo - 3|`. Any tempo of 1.5 or more, including a perfect 3.0, re-scores as 100.
2. Workload ratio (ACWR): the factor uses thresholds 0.8 and 1.5 as if risk grew monotonically from 0.8. An ACWR between 1.15 and 1.3, which the code itself treats as optimal, re-scores above 50, and because it is not above 1.3 the scorer prints "Training load too low". A genuinely low ACWR (0.3) re-scores as 0 and gets no advice.
3. Category scores are sums of weighted 0–100 terms with no cap, so they exceed 100.

## Evidence

`injury_risk.py:349-362`:

```python
            tempo_error = abs(tempo - 3.0)
            self.risk_factors.append(
                RiskFactor(
                    name="swing_tempo",
                    value=tempo,
                    threshold_safe=0.5,
                    threshold_high=1.5,
                    weight=0.4,
                    modifiable=True,
                    description="Backswing:downswing tempo ratio (coaching heuristic)",
                )
            )
            report.technique_risk_score += (
                self._value_to_score(tempo_error, 0.5, 1.5) * 0.4
```

`injury_risk.py:524-534`:

```python
                elif "acwr" in factor.name:
                    if factor.value > 1.3:
                        recommendations.append(
                            "Training load spike detected: Gradually increase practice volume, "
                            "avoid sudden increases in swing count."
                        )
                    else:
                        recommendations.append(
                            "Training load too low: Gradually increase practice to maintain "
                            "tissue resilience."
                        )
```

Reproduction (`../evidence/UD-K/injury_scorer_check.py.txt`):

```
--- ideal 3:1 tempo, nothing else
technique_risk_score: 0.0 top_risks: ['swing_tempo']
recommendations: ['Tempo mismatch: Practice with a metronome (3:1 ratio) to smooth out transition forces.']
--- ACWR=0.3: chronic_risk_score=25.0 recs=[]
--- ACWR=0.5: chronic_risk_score=15.0 recs=[]
--- ACWR=1.0: chronic_risk_score=0.0 recs=[]
--- ACWR=1.2: chronic_risk_score=0.0 recs=['Training load too low: Gradually increase practice to maintain tissue resilience.']
--- ACWR=1.29: chronic_risk_score=0.0 recs=['Training load too low: Gradually increase practice to maintain tissue resilience.']
--- ACWR=1.4: chronic_risk_score=10.0 recs=['Training load spike detected: Gradually increase practice volume, avoid sudden increases in swing count.']
--- unbounded category scores
technique: 150.0 chronic: 250.0 overall: 105.0 RiskLevel.VERY_HIGH
```

The existing tests use only `tempo_ratio = 4.0` and `acwr = 1.6` (`tests/unit/test_injury_analysis_coverage.py:54`, `:71`), which hide all three faults.

## Why It Is Wrong

The ranking (`:467-475`) and the recommendation loop (`:484-488`) both call `_value_to_score(factor.value, factor.threshold_safe, factor.threshold_high)`. That is only meaningful when `value` and the thresholds describe the same monotone quantity. For tempo the scored quantity is the error; for ACWR the risk is two-sided around 0.8–1.3. The category score and the stored factor therefore disagree: tempo 3.0 contributes 0 to the technique score and is simultaneously the top-ranked risk. The printed advice is the opposite of the scorer's own model in the ACWR case. A score documented as 0–100 (`_value_to_score` docstring, `:429`) must not reach 250.

## Impact

`workspace/comparison_indicator_workspace.py::InjuryIndicatorAdapter.compute_indicators` builds an `InjuryRiskScorer` and passes caller-supplied `swing_metrics` and `training_load` straight through, so the wrong `top_risks` and recommendations reach the comparison-indicator workspace ("injury_analysis" action). A golfer with ideal tempo is told to fix tempo; a golfer with an in-range workload is told to practise more; a detrained golfer is told nothing. The launcher lists this capability as "Injury Risk Analysis (Library Only)", so exposure today is through the library and the workspace adapter, not a GUI.

## Fix Specification

1. Add a field `score: float` (0–100) to `RiskFactor`. Every place that appends a factor must compute the score once and store it. Keep `value`, `threshold_safe` and `threshold_high` for display, but make them describe the same quantity as the score.
2. Tempo (`:345-362`): store `value=tempo_error`, keep thresholds 0.5 and 1.5, add `description="Deviation of backswing:downswing tempo from 3:1 (coaching heuristic)"`, and put the raw tempo in a new optional field `raw_value` (or in the description). Set `score = _value_to_score(tempo_error, 0.5, 1.5)`.
3. ACWR (`:389-410`): keep the two-sided model. Set `score = min(100.0, acwr_risk)`. Store `value=acwr`, and replace the thresholds by two new optional fields `safe_band=(0.8, 1.3)`; set `threshold_safe` and `threshold_high` to `None` or leave them out of scoring for this factor. Add a field `direction: Literal["low", "high", "in_range"]`.
4. `_compute_overall_scores` (`:467-475`): sort by `f.score`, and include a factor in `top_risks` only when `f.score > 0`.
5. `_generate_recommendations` (`:484-488`): use `factor.score > 50`. In the ACWR branch choose the text from `factor.direction` (`"high"` → spike text, `"low"` → too-low text). Because a low ACWR can reach at most `(0.8 - 0) * 50 = 40` with the present formula, either lower the recommendation trigger for this factor to `score >= 15` (ACWR ≤ 0.5) or change the low-side slope so that ACWR 0.5 scores above 50; state the chosen rule in a comment and in `INJURY_RISK_SCORER_LIMITATIONS`.
6. Clamp each category score with `min(100.0, ...)` before the weighted sum at `:451-454`.
7. Apply the same audit to the other factors (`kinematic_sequence`, `early_extension`, spinal and joint factors): the stored `value` and thresholds must be the ones used for the stored score.
8. Do not change the weights or cut-offs in this PR; they are disclosed engineering defaults. Keep the disclaimers.

## Tests to Add

In `tests/unit/injury/test_unit_injury_risk.py`:

- `test_ideal_tempo_is_not_a_risk` — `swing_metrics={"tempo_ratio": 3.0}` gives `technique_risk_score == 0`, `"swing_tempo" not in top_risks`, no tempo recommendation.
- `test_tempo_error_scoring` — tempo 4.0 scores 50 on the factor (`(1.0 - 0.5) / (1.5 - 0.5) * 100`), tempo 5.0 scores 100.
- `test_acwr_in_range_gives_no_recommendation` — parametrised over 0.8, 1.0, 1.2, 1.29: no ACWR text, factor score 0.
- `test_acwr_low_and_high_recommendations` — 0.3 gives the too-low text, 1.9 gives the spike text, never the other.
- `test_category_scores_bounded` — extreme inputs give every category score and the overall score within [0, 100].

## Acceptance Criteria

- [ ] `../evidence/UD-K/injury_scorer_check.py.txt` prints no tempo recommendation for tempo 3.0 and no "too low" text for ACWR 1.2.
- [ ] `top_risks` never contains a factor whose score is 0.
- [ ] All category scores and the overall score are within [0, 100] for any finite input.
- [ ] The five tests above pass; existing tests still pass without changed expectations.

## Size and Dependencies

S–M (about 120 lines including tests). Independent of other findings. `comparison_indicator_workspace.py` needs no change unless it reads `threshold_safe` for ACWR; check with `rg "threshold_safe" src`.

## Reproduction Scripts

- [`injury_scorer_check.py.txt`](../evidence/UD-K/injury_scorer_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
