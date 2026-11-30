---
issue: 16014
summary: "Add gated H2 radius-lock matched-phase perturbation sweep with WP-2 qualification gate and model_scenario provenance."
dl_state: "in_review"
next_step: "Independent exact-head review by a provider other than the author and d-sorgcodexagent, then merge."
branch: "ag/16014-cf-cp-perturbation"
---

## Review-Driven Contract Repairs (#16014)

Repairs taken from the exact-head review at `c6f63b051090`, which verified this module's ordering, provenance and serialisation and objected that the gate accepts telemetry it never evaluated:

- `QualificationInput` gained the `__post_init__` it never had. Its four numeric fields are refused unless they are actual numbers, so `"4.5"` can no longer be coerced into a passing comparison. Finiteness and range deliberately stay the gate's decision, so every threshold still surfaces as a named violation instead of an exception.
- `work_ledger_status` lost its `"resolved"` default and must now be reported. An omitted WP-2 verdict can no longer be counted as an earned qualification — the same unevaluated-pass shape as `below_resolution_floor` in #16029 — and the gate already blocks any status that is not `"resolved"`.
- `QualificationGateResult` carries `applied_bounds` and `evaluated_inputs`, and `to_dict()` emits both, so `export_model_scenario_dict` shows which thresholds judged the verdict. Qualifying under `QualificationBounds(1e18, 1.0, 1e18, 1e-9)` was previously indistinguishable from rigorous qualification; it is not any more. Non-finite telemetry is recorded in its readable form so the payload stays valid under `allow_nan=False`.
- `H2PhaseSweepSample.to_dict()` tags its payload `provenance_tag="model_scenario"` with `observational_claim=False`, matching the module docstring's claim that every exported payload carries them.
- Phase and lock-strength validation moved ahead of the gate into `_validated_axes`. A blocked sweep previously returned quietly on axes that a qualified sweep would reject, reporting a caller error as a clean refusal.

Left alone by this section, because they need WP-1/WP-2 geometry and an empirical anchor rather than a local edit: the `speed_delta_mps` identity in `H2PhaseSweepSample.__post_init__`, the single-`eff_r` derivation of the nine samples, and the provenance of `contraction_ratio` and `release_lag_gain_deg`. No bound value was changed.

## The Gate Now Re-Derives WP-2's Verdict (#16014)

The review's blocker was that this is "not a WP-2 qualification gate": nothing tied the telemetry to the ledger, so "a sweep can be reported as qualified without WP-2 ever having run". A full import of `cf_cp_uncertainty_ledger` is impossible on this branch (the module is unmerged on #16029), but the status contract is not a mystery that has to be trusted, and this closes what a local edit can close:

- `WP2_WORK_STATUSES`, `WP2_CLOSURE_RELATIVE_RESIDUAL` (0.02) and `WP2_WORK_FLOOR_J` (1.0 J) mirror `cf_cp_uncertainty_ledger` at #16029 head `980379181d`, with a post-merge dedupe note. `QualificationInput` refuses a status outside the ledger's vocabulary — `"unresolved"` or `"RESOLVED"` is now a construction error, not a silent gate violation dressed as a WP-2 outcome.
- A `"resolved"` claim is re-derived from the two numbers WP-2 derives it from: `|residual| / denominator > 2 %`, or a denominator below the registered 1 J floor, contradicts the status and the gate blocks with a `contradicts the WP-2 closure contract` violation. A hand-typed `"resolved"` over a non-closed ledger no longer qualifies — the 4.5 J on 120 J fixture (3.75 %) this file's own section used is itself such a case and now fails, which is why the test baseline moved to a genuinely closing 2.0/120 pair.
- The closure budget and floor join `applied_bounds`, so the exported verdict shows which contract judged it.
- Still open, and named so rather than papered over: importing the audit object once #16029 merges, a `kappa_cv` producer (none exists anywhere in the wave), and the self-confirming `speed_delta_mps` identity, which needs WP-1 geometry to anchor.

## The Bounds Are Read From the Recorded Contract (#16014)

The review's second blocker was that `QualificationBounds` were "inline literals checked only for sign/range, nothing from `src/config/parity_tolerances.yaml` (which registers no CF/CP regime)", and that "a reader cannot tell rigorous qualification from a bought one". The earlier repair published the applied bounds, which makes a bought verdict _visible_; it does not make one _impossible_, which is what the review asked for. Two lanes recorded this as blocked on #16049 ("not on this branch yet, so nothing here imports it") — #16049 merged at 14:04Z on 2026-11-29, so the seam exists and the deferral no longer holds:

- `parity_tolerances.yaml` gained a `cf_cp_qualification` regime with `issues: [16013, 16014]` and the four thresholds recorded: `power_residual_j` 15.0, `attrition_rate` 0.15, `kappa_cv` 0.25, `work_denominator_floor_j` 10.0.
- `QualificationBounds` now reads those numbers through `registered_maximum` at import, so the defaults and the record cannot drift, and `__post_init__` refuses any bound the record does not allow. The review's `QualificationBounds(1e18, 1.0, 1e18, 1e-9)` — which returned `passed=True` over 999 J of residual work — now raises `ParityToleranceError` at construction. Tighter bounds remain legal, because the record is a ceiling on permissiveness and not a fixed value.
- `work_denominator_floor_j` is a floor, so the permissive move is _downward_; `require_within_registered_budget` only models ceilings, hence the explicit comparison, and the schema's `max` key carries the recorded floor with its direction stated in the regime description.
- `QualificationGateResult` gained `bounds_source`, naming `parity_tolerances.yaml` and the budget in the exported payload, and a gate that publishes bounds must name their record (`__post_init__` enforces it).
- Two tests that had been written to prove widened bounds _travel_ with the verdict now use a legal tightening and additionally assert the widened pair is refused: what they were demonstrating was the defect.

No threshold value changed. Still open and unchanged from the section above: the `cf_cp_uncertainty_ledger` import (blocked on #16029, which is still unmerged), a `kappa_cv` producer, and the unanchored `eff_r` sweep chain.

## The Gate Tags Its Own Verdict and Refuses an Unattributed Kappa (#16014)

Two findings from the third-lane evidence note at head `83a85b4324`, both closed in `cf_cp_perturbation.py` without touching a threshold value:

- `QualificationGateResult.to_dict()` now emits `provenance_tag="model_scenario"` and `observational_claim=False`. The class is in `__all__` and `evaluate_wp2_qualification_gate` returns it directly, so a caller that serialised a qualification without building an `H2PerturbationSweepReport` exported an unattributed verdict while the module docstring claimed every exported payload carried the tags. The sample half of that promise had landed, the gate half had not; the docstring is now literally true for all three export paths (report, sample, gate).
- `kappa_cv` has one named referent and can no longer buy a qualification on its own. The wave carries three unrelated kappas (WP-1 curvature `kappa_h` in 1/m, WP-2 `kappa_h: ObservableUncertaintySummary`, WP-3 Cohen's kappa), and the bound registered as `cf_cp_qualification.kappa_cv` matched none of them by name, so binding it to the wrong one would silently judge a different quantity. `KAPPA_CV_DEFINITION` states the producer and formula (`kappa_h.std / kappa_h.mean` from `cf_cp_uncertainty_ledger`, explicitly not Cohen's kappa), and `QualificationInput` gained `kappa_cv_source`: an unattributed ratio is now a blocking violation, because no module on this branch produces the reading while #16029 stays unmerged. `evaluated_inputs` publishes the attribution and `bounds_source` the definition, so a reader of a verdict can see which kappa judged it. Fail-closed by design: on this branch the gate cannot be satisfied by typing `0.10`, which is what every fixture here used to do.

Deliberately not done here: the note's first suggestion was to name the producer in the `cf_cp_qualification` regime _description_ in `src/config/parity_tolerances.yaml`. That file is byte-identical between this head and sibling PR #16030 (blob `57726384d6f0`) and issue #16013 is under another lane's live lease, so editing the shared block from one side only makes the sibling merge either conflict or silently reinstate the old text. The referent is therefore pinned in code, where the comparison happens and where a test guards it. The YAML description update is left as a post-#16030 follow-up; `kappa_cv` remains the only bound in the regime with no producer, which the gate now refuses instead of crediting.

## The Kappa Attribution Has to Name a Registered Producer (#16014)

The previous section closed with "on this branch the gate cannot be satisfied by typing `0.10`". Measured at head `676810d20e` on 2026-11-30, that is not what the shipped rule did: `kappa_cv_source` was tested for `not .strip()`, so any non-blank string credited the reading. `evaluate_wp2_qualification_gate(QualificationInput(2.0, 0.05, 0.10, 120.0, "resolved", kappa_cv_source="trust me"), QualificationBounds())` returned `passed=True` with nine samples, and so did `kappa_cv_source="Cohen's kappa from WP-3"` — the exact referent the section above says "silently judges a different quantity". The control was decorative: it refused a blank field and nothing else, so the fail-closed claim was about intent rather than behaviour.

- `KAPPA_CV_PRODUCERS` is now the closed set of origins a claim may name, holding the single producer `cf_cp_uncertainty_ledger`. An attribution outside it is a blocking violation (`names no registered producer; accepted: ...`), which is what makes the referent binding real: a caller can still misreport the number, but cannot misreport _which_ kappa it came from.
- The gate distinguishes three cases instead of two — unattributed, misattributed, and attributed-to-a-known-producer. The stand-in prose the two test modules used (`"test stand-in: WP-2 kappa_h summary (std 0.2 / mean 2.0)"`) is now itself a violation, and both fixtures declare the producer instead.
- `_kappa_cv_producer_importable()` asks the import system whether the named producer resolves on this branch, and `evaluated_inputs` publishes the answer as `kappa_cv_producer_importable`. On this head it is `False`, because #16029 is unmerged — so a payload can no longer read as an earned WP-2 qualification without also stating that its producer is absent. The flag is measured, never read back from the claim, and the test that covers it flips it with a `find_spec` stub to show what #16029 merging changes without a call site moving.
- Promotion of "named but absent" from disclosure to violation is deliberately _not_ taken here. Making the registry entry blocking would leave no way to qualify at all, which deletes the sweep the issue asks for and strands the sibling gates that share this module's contract; it belongs with the real producer import once #16029 lands.

One contract leak came out of the same sweep probe: `PhaseLockCondition` requires `speed_exponent` to be finite, while `_simulate_phase_lock_sample` raises the sub-one radius ratio to it, so a finite exponent such as `-9000` escaped `run_gated_h2_radius_lock_sweep` as `OverflowError` — the one rejected input in this module that was not a `ValueError`. The derivation now converts it into the module's own contract error and names both factors. No threshold value was changed, and `src/config/parity_tolerances.yaml` is still untouched for the reason recorded above (byte-identical with the leased sibling #16030).

Still open after this section, unchanged: the `cf_cp_uncertainty_ledger` import once #16029 merges, the real `kappa_cv` producer behind `KAPPA_CV_PRODUCERS`, the YAML regime description that names the referent (post-#16030), and the unanchored `eff_r` chain — the derived modelled radius is still not published in a sample, so the audit trail records the curvature change without the radius that produced it.
