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

## The Credited Producer Name and the Floor's Direction (#16014)

Driving the shipped gate at `00bd589bcd` rather than re-reading the sections above found two residues in the control that section added. No threshold value changed and `src/config/parity_tolerances.yaml` is still byte-identical with the leased sibling #16030 (blob `57726384d6f0`).

- The registry matches `kappa_cv_source.strip()` but `evaluated_inputs` published `q_input.kappa_cv_source` unchanged, so `kappa_cv_source="  cf_cp_uncertainty_ledger  "` (also `"\n"` and `"\t"` variants) returned `passed=True` while the verdict recorded a producer name that `KAPPA_CV_PRODUCERS` itself rejects. The field exists to make _which_ kappa a verdict came from auditable; a post-#16029 audit selecting qualified verdicts on that name would silently drop exactly the rows the registry vouches for, and the padded claim is indistinguishable from a misattributed one in the export. The gate now publishes the form it matched. Red-first: three parametrised cases failed before the one-line change, all 70 pass after.
- `work_denominator_floor_j` is a minimum recorded under the schema's `max` key, so its permissive direction is downward and the repo's loosening detector cannot see it: `_check_drift` skips any `new_max <= old_max` (scripts/validate_parity_capability_matrix.py:305) and `validate_paths` passes no baseline at all, so the committed-package test never runs the drift check. Measured, not assumed: lowering the recorded floor 10.0 → 2.0 in a scratch copy leaves `test_defaults_are_the_recorded_maxima` and the WP-2 contract suite green, and trips only `test_a_bound_looser_than_the_record_is_refused`, whose 9.99 case goes red by accident rather than by design and would have to be rewritten with any legitimate tightening. `test_the_recorded_work_denominator_floor_can_only_rise` states the invariant on its own terms so a drop needs a deliberate edit plus a `parity_capability_changelog.yaml` entry.

Reported rather than fixed here, because it belongs to #15794's shared validator and not to this module: `_check_drift` has no notion of a bound whose direction is inverted, and nothing in CI compares the committed tolerances against a baseline. `instantaneous_dynamics.torque_floor_nm` and `ground_contact.vertical_load_threshold_n` avoid the problem by recording the bound in the direction where a higher value is looser; `work_denominator_floor_j` cannot be expressed that way, so either the schema gains a direction or the drift check stays blind to floors. Wiring a baseline into `validate_paths` is a separate change on files this branch does not own.

## The Published Row Now Carries the Radius It Was Derived From (#16014)

The section above closed by naming this leak rather than fixing it: "the derived modelled radius is still not published in a sample, so the audit trail records the curvature change without the radius that produced it." Re-measured at `9b9002f0ee`, that was still true, and it is the half of the review's finding 3 that a local edit can actually close: the review objected that "all 9 samples derive from a single `eff_r` per phase with no empirical anchor", and until the radius is in the payload a reader cannot see the shared lever, let alone check the number next to it. No threshold value changed and `src/config/parity_tolerances.yaml` is still byte-identical with the leased sibling #16030 (blob `57726384d6f0`).

- `H2PhaseSweepSample` gained `baseline_radius_m` and `modelled_locked_radius_m` as required fields. They have no defaults for the same reason `work_ledger_status` and `kappa_cv_source` lost theirs: a row that can be built without stating its geometry is a row whose geometry was never checked.
- The pair is bound by contract, not by convention. Both must be finite and positive; `modelled_locked_radius_m > baseline_radius_m` is refused because a radius lock contracts the radius, so a dilated pair cannot have come from this model; and `curvature_delta_inv_m` must now recompute as `1/r_locked - 1/r_baseline` within `rel_tol=1e-9`, which retires the last independently typable number on the row. Red-first: 11 failures before the module change, 82 pass after, and the refusal is demonstrated rather than asserted — the row `(..., -4.5, 0.08, 0.65, 0.62)` is rejected with `curvature_delta_inv_m 0.08 disagrees with the published radii (0.0744416873449 from 0.65 m to 0.62 m)`.
- The publication is load-bearing, not decorative. From the radii plus the speeds already in the payload, a reader recovers the two constants the review called unsourced: contraction `1 - r_locked/r_baseline` returns 0.01/0.02/0.04, 0.02/0.04/0.08 and 0.035/0.07/0.14 across the three phases, and `ln(v_pert/v_base) / ln(r_base/r_locked)` returns `-0.85`, `-1.0` and `-1.15` — the `contraction_ratio` and `speed_exponent` this module previously kept private. The single shared `eff_r` per phase that finding 3 objected to is now visible in the export instead of only in the source.
- Not claimed here: an empirical anchor for that chain. The nine samples still derive from one modelled radius per phase, `release_lag_gain_deg` is still a modelled gain, and the anchor needs WP-1/WP-2 geometry and real capture data, which stays open under epic #16010. Publishing the geometry makes the gap auditable; it does not close it, and this section does not say that it does.

Verification: 82 passed across the three WP-4 files on py 3.12 (70 before the change, 12 added); the whole `tests/unit/biomechanics` suite ran to 100 % with no failures and 3 unrelated optional-dependency skips; `ruff check` and `ruff format --check` clean on both touched files; `mypy` replayed through `pre-commit run mypy --hook-stage pre-push` passes; `check_module_size_budget.py` reports all modules within budget. No consumer outside this PR imports the module, so the added required fields break no existing caller.

## An Unattributed Verdict Can No Longer Be Built at All (#16014)

Driving the shipped objects at `7b95fcc18f` rather than reading the sections above found the one
remaining route to a qualification that judged nothing. `QualificationGateResult(True, "qualified",
())` constructed cleanly, and attached to `H2PerturbationSweepReport` it exported with
`sweep_executed: true`, `gate.passed: true`, `applied_bounds: {}` and `bounds_source: {}` - a
qualified WP-2 verdict naming no threshold and no record. That is review finding 1's "a qualified
payload can be produced without the ledger ever having run", surviving one object downstream of the
telemetry checks that closed it. The section above states the intended invariant - "a gate that
publishes bounds must name their record (`__post_init__` enforces it)" - and the enforcement was
conditioned on `applied_bounds` being non-empty, so publishing nothing was exactly the way round
it: a self-defeating guard. No threshold value changed and `src/config/parity_tolerances.yaml` is
still byte-identical with the leased sibling #16030 (blob `57726384d6f0`).

- `QualificationGateResult.__post_init__` now requires both halves of that contract for every
  verdict, pass or block: non-empty `applied_bounds` and `bounds_source["record"]` naming
  `parity_tolerances.yaml`. This costs no real producer anything - `evaluate_wp2_qualification_gate`
  always publishes all six judged values plus the record, so the gate's own output is unchanged and
  only a hand-built verdict is affected. The class is in `__all__` and the gate returns it directly,
  which is why the invariant belongs on the object rather than on the sweep report that wraps it.
- The two invariant fixtures in `test_cf_cp_perturbation_16014.py` were themselves buying verdicts
  through the hole (`QualificationGateResult(True, "qualified", ())`), so they now obtain them from
  the evaluator; a fixture that has to bypass a guard to set up is evidence about the guard.
- Red-first: the two new tests failed at the unmodified head (13 passed, 2 failed) and all 84 pass
  after the change; re-running the probe shows `bare_qualified_no_bounds` and
  `blocked_with_bounds_missing` now raising `ValueError` while the evaluated gate still builds with
  six bounds and the record named.

Deliberately not taken here, for the reason already recorded above: promoting "named but absent" in
`kappa_cv_producer_importable` from disclosure to violation. Every qualified verdict on this branch
carries that flag as `False`, because #16029 is unmerged, so making it blocking would leave no way
to qualify at all and would delete the sweep the issue asks for. It belongs with the real producer
import. Also unchanged and still open: the `cf_cp_uncertainty_ledger` import once #16029 merges, the
real `kappa_cv` producer, the YAML regime description (post-#16030), the `speed_delta_mps` identity
that needs WP-1 geometry, and the empirical anchor for the `eff_r` chain.

Verification: 84 passed across the three WP-4 files on py 3.12 (82 before the change, 2 added); the
whole `tests/unit/biomechanics` suite is green at 682 passed / 3 skipped / 0 failed in 95 s;
`ruff check` and `ruff format --check` clean on all three touched files; `mypy` replayed through
`pre-commit run mypy --hook-stage pre-push` passes.

## A Verdict Must Attest to the Record It Names, Not Merely Cite It (#16014)

The section above made every verdict publish thresholds and a record name. Driving the shipped class
at `f6875f472f` showed that the control checks the _presence_ of provenance and never its _content_,
so four routes to a qualification that consulted nothing were still open, each measured by
constructing the exported object:

- `applied_bounds = {power 1e18, attrition 1.0, kappa 1e18, floor 1e-9}` with
  `bounds_source["record"] = "parity_tolerances.yaml"` constructed and exported `passed: true`.
  Those are the exact numbers the review bought and #16049 refused on `QualificationBounds`; the
  verdict carried them unchecked, so naming a record the payload never read was enough.
- `applied_bounds = {"whatever": 1.0}` satisfied "must name the thresholds", so all four governed
  numbers could be omitted while the payload still claimed provenance.
- `passed=True` published beside `kappa_cv` 5.0 and its own `max_kappa_cv` 0.25, beside
  `work_ledger_status="closure_violation"`, beside `kappa_cv_source="Cohen's kappa"`, and beside
  `kappa_cv_producer_importable=True` on a branch where `find_spec` says the producer is absent. The
  availability flag was measured rather than declared at the gate, and self-certifiable again one
  object downstream.
- `H2PerturbationSweepReport("model_scenario", qualified_gate, ())` exported
  `sweep_executed: true, samples: []` - a sweep that ran and produced nothing to read.

No threshold value moved and `src/config/parity_tolerances.yaml` is untouched (still blob
`57726384d6f0`, byte-identical with the sibling #16030).

- The input-to-threshold pairing now lives in one table (`_GOVERNED_CEILINGS`,
  `_WORK_DENOMINATOR_CRITERION`, `_MIRRORED_WP2_CONTRACT`) read by the evaluator that decides _and_
  the verdict that reports the decision, so a criterion added to one cannot be left unbound in the
  exported payload. `evaluate_wp2_qualification_gate` builds its ceiling loop from the same table;
  its violation messages and their order are unchanged.
- `QualificationGateResult.__post_init__` rebuilds a `QualificationBounds` from the numbers the
  verdict itself publishes. That class is the single authority on what the record permits, so
  loosened, missing and foreign keys are refused by reusing the existing rule instead of restating it
  - and `ParityToleranceError` is a `ValueError`, so the refusal stays inside the module's contract.
    `rate 1e18` is refused by the range check before the record comparison runs, which is the other
    message a caller sees; the test names both paths rather than asserting one that cannot occur.
- The two mirrored WP-2 numbers must equal the constants the gate applies, so a payload cannot widen
  the closure contract it claims to have satisfied.
- A `passed=True` verdict is re-derived against its own `evaluated_inputs`: no published reading may
  breach its published ceiling or fall under its published floor, the ledger status must be
  `"resolved"`, the kappa attribution must be in the registry, and the availability flag must match
  what the import system measures. The rule is directional on purpose - blocked verdicts exist to
  publish telemetry that breaches their bounds - and it is the same principle this branch already
  applies to WP-2, where a hand-typed `"resolved"` is re-checked instead of accepted on assertion.
- `H2PerturbationSweepReport` refuses a qualified report carrying no samples; a verdict on its own is
  exported through `QualificationGateResult.to_dict`, which already carries the tags. Two fixtures
  had been using the empty shape to reach the exporter, so they now drive the real sweep.
- Red-first: 17 of the 21 new cases fail at the unmodified head and only the 4 accepted-boundary
  cases pass, so the additions demonstrate an absent control rather than a renamed one.
- Mutation sweep on the final code, to show the new guards bind rather than merely pass: removing the
  record attestation fails 8 tests, removing the pass-claim re-derivation fails 8, allowing a
  qualified empty report fails 1, dropping `kappa_cv` from the shared pairing table fails 7 (the
  single table is load-bearing on both sides), un-checking the mirrored WP-2 value fails 1,
  inverting the floor direction fails 33, and removing the producer-registry and availability checks
  each fail 1. Eight of eight caught against a green baseline.

Deliberately not taken: the report-level cross-row geometry rule (rows sharing a phase must share one
baseline and contract monotonically with lock strength), which is the half of review finding 3 that
needs the empirical `eff_r` anchor and stays under epic #16010; promoting "named but absent" in
`kappa_cv_producer_importable` from disclosure to violation, which belongs with the `cf_cp_uncertainty_ledger`
import once #16029 lands; and the floor-aware shared drift check, which belongs to #15794's validator.
Still open from the sections above: the real `kappa_cv` producer and the `speed_delta_mps` identity
needing WP-1 geometry.

Verification: 105 passed / 0 failed across the four WP-4 files on py 3.12 (84 before the change, 21
added); `tests/unit/biomechanics` ran to 100 % with 703 passed, 0 failed and 0 errors; `ruff check`
and `ruff format --check` clean on all touched files; `mypy` replayed through
`pre-commit run mypy --hook-stage pre-push` passes; `check_module_size_budget.py` and
`scripts/ci/check_architecture_budget.py` report both changed files within budget;
`scripts/ci/run_code_quality_check.py` reports zero findings on them. No consumer outside this PR
imports the module, so the tightened invariants break no existing caller.

## The Payload Says the Sweep Is Closed-Form (#16014)

Finding 3 of the exact-head review offered a choice: compute the sweep from something independent of
the closed-form `eff_r` chain, **or say that it is a closed-form sensitivity illustration and cite the
source of the phase table and the two physical constants**. The first half stays blocked — a real anchor
needs WP-1 geometry and measured radii, and inventing one is the fudge this wave exists to prevent. The
second half was still unmet at `7b6cbdad0b`: the sections above name the open items, but never in those
words, and nothing in the module said where `_DEFAULT_PHASE_CONDITIONS`, `contraction_ratio` or
`release_lag_gain_deg` came from. What shipped:

- `SWEEP_DERIVATION` states that each row follows from one modelled `eff_r` per phase, so nine rows
  carry one free parameter per phase rather than nine observations.
- `PHASE_CONDITION_PROVENANCE` names the table and both constants and records them as model-internal
  assumptions with no empirical or literature source. That is the honest form of "cite the source":
  there is no source to cite, so the payload says so instead of leaving the gap to be noticed later.
- Both are emitted by `export_model_scenario_dict`, so the claim reaches whoever reads the JSON.
  `provenance_tag="model_scenario"` already refused to call the rows observational, but a tag says
  _not measured_, not _why not_ — which is how an analytical illustration ends up quoted as a
  simulation whose capture input merely went unmentioned.
- The same statement sits above the table at its definition, so it is at the numbers as well as in the
  export, and both constants are in `__all__` next to `KAPPA_CV_DEFINITION`, which they mirror.
- `test_disclosure_does_not_overclaim_an_empirical_input` scans the module for loader call forms
  (`np.load(`, `read_csv(`, `open(` and friends) and fails if one appears. The disclosure cannot run
  ahead of the code: wiring a measured anchor later means editing the claim, not contradicting it in
  silence. Only call forms are matched, never the word, because the module's own comments discuss
  measurements while reading none.

Deliberately unchanged: no bound, no threshold and no physical constant was altered, and the closed-form
chain itself still needs the empirical anchor described above before any of these rows can be read as
anything but an illustration.

Verification for this round: red-first, 5 of the 6 new cases fail at `7b6cbdad0b` (`KeyError` on each new
key, the `__all__` membership assertion and the serialised-payload assertion) while the loader guard
passes; injecting an `open("capture.csv")` call into the module flips exactly that guard to red and
nothing else, which is the proof it binds. 111 passed / 0 failed across the five WP-4 files, and
`tests/unit/biomechanics` reaches 100 % apart from three `test_rust_muscle.py` parity failures measured
identical with this change reverted — a local rust-extension artefact, not this diff. `ruff check`,
`ruff format --check`, `mypy` replayed through `pre-commit run mypy --hook-stage pre-push`, `prettier`,
`check_module_size_budget.py` and `scripts/ci/check_architecture_budget.py` are clean on the touched
files. Adding two payload keys breaks no caller: the only consumers of this module are inside this PR.

## The Verdict Re-Derives Every Rule the Gate Applies (#16014)

The section above records the pass rule as "the ledger status must be `"resolved"`", on the principle
that "a hand-typed `"resolved"` is re-checked instead of accepted on assertion". Measured at
`4063ac0f457` by rebuilding the exported verdict from a real gate run and replacing one field at a
time, the verdict re-read the assertion and never re-checked the pair that produces it, and two further
rules the evaluator applies were not re-derived at all:

- The **closure pair**. `evaluate_wp2_qualification_gate` blocks 14 J of residual on a 120 J
  denominator with `work_ledger_status 'resolved' contradicts the WP-2 closure contract` — a 0.117
  relative residual against the 0.02 budget the verdict itself publishes. Hand-built with
  `passed=True`, the identical payload attested, because `_pass_claim_matches_its_payload` re-read
  the `"resolved"` _label_ and never re-derived the pair that produces it. The same row at 2 J on
  20 J (0.10 relative) certified too. Neither breaches a ceiling, so no existing rule could see it.
- **Non-negativity**. The gate records `attrition_rate is negative: -1.0` as a violation; a verdict
  publishing that reading as qualified passed, because `-1.0 > 0.15` is false. A one-sided ceiling
  comparison silently turns every governed threshold into a two-sided one in the opposite direction.
- The **provenance the verdict claims**. Only `bounds_source["record"]` was checked, so a payload
  could omit `budget` and `kappa_cv_definition` entirely, or publish `budget: "cf_cp_inference"` — a
  real sibling regime in the same record, with different numbers that never judged these ceilings —
  and `kappa_cv_definition: "Cohen's kappa agreement between raters"`, the one referent
  `KAPPA_CV_DEFINITION` exists to rule out. The ceilings stay registered and correct throughout, so
  the defect is invisible to any numeric check and lands in the export as a qualified sweep with a
  false account of what qualified it.

What shipped, with no bound, threshold or physical constant altered and `parity_tolerances.yaml`
untouched (still blob `57726384d6f0`, byte-identical with the sibling #16030):

- The governed-reading loop now requires each value inside `0..ceiling` rather than merely at or
  under the ceiling, which is the rule the gate already applies.
- A `passed=True` verdict re-derives the closure pair from the numbers travelling in its own
  `applied_bounds`, not from a second copy of the WP-2 constants: `_attest_to_the_record` has already
  refused any verdict that spoofed those two values, so the payload stays the single authority and no
  contract is restated here.
- `_REQUIRED_PROVENANCE` is the third pairing table in the same place as `_GOVERNED_CEILINGS` and
  `_MIRRORED_WP2_CONTRACT`, and `__post_init__` holds every verdict — pass _or_ block — to it, since a
  refusal misattributes just as loudly and serialises through the same `to_dict`.
- The overclaiming docstring is replaced by the list of what is actually re-derived, so the next
  round cannot read coverage out of a slogan. This is the fourth time on this issue that a section's
  own summary of its guard was wider than the guard.

Verification for this round: red-first, 11 of the 17 new cases fail at the unmodified head and the 6
that pass are the accepted-boundary half — a genuine gate verdict round-tripping, the nine-row sweep
still exporting under `allow_nan=False`, and a blocked verdict still publishing the telemetry it
rejected. The gate is the oracle in the parametrised cases rather than a hand-written expectation, so
the control cannot go red for being tighter than the evaluator without those boundary rows firing.
128 passed / 0 failed across the six WP-4 files; `tests/unit/biomechanics` is 819 passed / 1 skipped /
3 failed, the three being the same `test_rust_muscle.py` local-extension artifact recorded in the
section above, in a file this diff does not import and which CI runs green at this head. `ruff check`,
`ruff format --check` and `mypy` replayed through `pre-commit run mypy --hook-stage pre-push` are
clean, as are `scripts/ci/check_file_size_budget.py` and `scripts/ci/check_architecture_budget.py`.
No new payload key and no changed value, so no consumer is affected; the module still publishes the
same six bounds and three provenance fields it already did.

## Exact-Head Review Repairs at `a56547ae4d3c` (#16014)

Both medium findings from the 2026-12-03 exact-head review are closed, each with a red-first test in `test_cf_cp_gate_review_findings_16014.py`:

- **An absent producer no longer qualifies the gate.** `evaluate_wp2_qualification_gate` adds a `does not resolve` violation when the registered `kappa_cv` producer fails `find_spec`, and `QualificationGateResult` refuses a hand-built pass that credits one. The gate stays blocked until #16029 lands `cf_cp_uncertainty_ledger`, and then it opens with no call site changed. Qualified-path tests opt into the `kappa_producer_on_branch` fixture (`tests/unit/biomechanics/conftest.py`), which stands the producer in through `find_spec` instead of weakening the gate.
- **A validated verdict is now read-only.** `applied_bounds`, `evaluated_inputs` and `bounds_source` are frozen in `__post_init__` before anything is judged, so a holder can no longer publish `qualified` beside a 9999 J residual or a 1e18 ceiling. The freeze uses a read-only `dict` subclass rather than `MappingProxyType`, because `dataclasses.asdict` deep-copies non-dict mappings and a mappingproxy cannot be copied. A round-trip test pins that `asdict(verdict)` still works.

## Kappa CV Must Recompute From the Ledger's `kappa_h` Summary After #16029 (#16014)

Merging `origin/main` after #16029 landed made `cf_cp_uncertainty_ledger` importable, which removed the only thing the previous section's control decided. Measured on the merged tree before this change: `QualificationInput(0.5, 0.05, 0.01, 500.0, "resolved", kappa_cv_source="cf_cp_uncertainty_ledger")` returned `passed=True` with all nine sweep rows. A name plus a typed ratio qualified again, which is the 2026-11-29 review's finding 1 back in force. The suite stayed 135/135 green because every qualified-path fixture typed a bare `0.10`.

- `QualificationInput` gains `kappa_h_summary`, which must be the ledger's own `ObservableUncertaintySummary` or `None`. A mapping, number or string is a construction error.
- The gate fails closed unless `kappa_cv` recomputes as `kappa_h.std / kappa_h.mean` within `rel_tol=1e-9` (the ledger's own `_DERIVATION_RTOL`). A missing summary, a mean that is not positive, or a disagreeing ratio is a blocking violation, so `kappa_cv=0.01` cannot ride on a summary whose spread is 0.10.
- `evaluated_inputs` publishes `kappa_h_mean` and `kappa_h_std`. `QualificationGateResult` re-derives a pass from them through the same `_kappa_cv_binding_violation` helper the evaluator uses, so a hand-rebuilt verdict cannot drop or bend the summary.
- The "#16029 unmerged" wording in `KAPPA_CV_DEFINITION`, the field comment and the unattributed-violation message no longer matches `main` and is corrected.
- Red-first: `test_cf_cp_kappa_cv_binding_16014.py` adds 12 cases that all fail before the change. One of them is an end-to-end run through `propagate_observable_uncertainty`. Stubbing the binding helper to return `None` fails 7 of them. The existing qualified-path fixtures now carry a matching `kappa_h` summary.
- Follow-up, not taken here: `WP2_WORK_STATUSES`, `WP2_CLOSURE_RELATIVE_RESIDUAL` and `WP2_WORK_FLOOR_J` are still mirrored copies even though the ledger is now importable. Deduplicating them against `PREREGISTERED_CF_CP_TOLERANCES` is a separate change.

## The Gate Reads `kappa_h` From the Uncertainty Report (#16014)

The exact-head review at `9b700d475550` measured that any `ObservableUncertaintySummary` qualifies as `kappa_h`. `psi_hub` is that same type, so a sibling whose `std / mean` equals the typed `kappa_cv` returned `passed=True`. `test_a_sibling_observable_is_not_credited_as_kappa_h` failed on that head and passes after this change.

- The gate credits moments only from `PropagatedUncertaintyReport.kappa_h`. A free summary is a blocking violation, and its numbers are not published as `kappa_h_mean` or `kappa_h_std`.
- A qualified verdict publishes `kappa_h_origin` as `PropagatedUncertaintyReport.kappa_h` and refuses a pass that omits it.
- Qualified fixtures pass the report through `report_for_kappa_h`, so the sibling observables stay one construction.

No threshold value changed. The mirrored WP-2 closure constants stay as the previous section left them.
