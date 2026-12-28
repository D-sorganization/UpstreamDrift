---
issue: 14559
summary: "SHOW-C3 matched-model acceptance now names the ROM and velocity limits its solved swing reaches, with peak/limit evidence in acceptance.json (#14559 line 2)"
dl_state: "in_review"
next_step: "Independent exact-head review by a non-Qwen lane; arm only via safe_arm_pr.py after that PASS."
branch: "qwen/14559-kinematic-binding-report"
paths: "src/shared/python/impact_optimization/trust_region_acceptance.py,src/shared/python/impact_optimization/kinematic_binding.py,tests/unit/impact_optimization/test_kinematic_bindings_14559.py"
---

Branch `qwen/14559-kinematic-binding-report`, grounded at `origin/main` 57bfe30757.
Sibling open PR #17768 (branch `feat/upstreamdrift-14559-live`) works the
`trajectory_optimiser` guard slice of the same issue; the two touch disjoint
files.

`optimize_impact_targets_on_matched_swing` is the entry point that scores
acceptance line 1 on the matched model (`full_body_ladder_run --acceptance`), yet
its `binding_constraints` named only `trust_region_radius` and
`envelope:<joint>`. Range of motion and joint rate are hard constraints on an
accepted result per supervisor ruling D29 and are already classified for the
ladder by `kinematic_binding`, so the one artifact meant to be auditable could
record a clean verdict on a swing that over-rotates past a declared range. The
verdict now collects those bindings through the existing classifier, spells them
`ROM:<joint>:<side>` / `velocity:<joint>` (the same keys
`PhysiologicalEnvelope.assumed_limits` uses, so a label reads back through
`limit_is_assumed` without a second vocabulary), and writes peak, limit,
utilisation and the assumption-limited provenance (D32) into `acceptance.json`.

Deliberately not changed: `tolerances_met` still scores acceptance line 1 only.
Whether a ROM or velocity breach should void a #14559 verdict is a tolerance
ruling over this gate — D29 was written for ladder rungs — so the breach is
reported and flagged by `over_kinematic_limit` instead of being gated here.
Acceptance line 1 stays open for its own reason: the committed `driver_v2` fit
exceeds its own torque capacity on 11 of 12 controlled joints, so no search
inside the envelope can meet it until the owner names the accepted reference fit
(issue comments 2026-12-21 and 2026-12-23).

Validation: TDD — `tests/unit/impact_optimization/test_kinematic_bindings_14559.py`
was written first and failed (10 tests, `ImportError: cannot import name
'binding_label'`, then two wrong-side assertions corrected against measured
data). After the change: `pytest tests/unit/impact_optimization` 721 passed; the
new module alone 10 passed, and with `test_matched_swing_acceptance_14559`,
`test_binding_threshold_14559`, `test_kinematic_hard_limits` and
`test_baseline_inside_envelope_14559` 93 passed; `ruff check` and
`ruff format --check` clean on all three touched files;
`scripts.ci.check_architecture_budget --base-ref origin/main` reports the changed
production files within budget; `src/tools/code_quality_check.py` rc 0; zero
`9.8`/`9.81` literals. `mypy --python-version 3.13` reports no error in either
touched file (its 57 remaining errors are pre-existing ones in unrelated
`plotting/renderers`, `drake`, `pose_estimation` and `workspace` modules; the
default `--python-version` aborts inside the installed `jax` stubs, which is a
host artifact, not a finding in this diff). No new `src/` file, so no
divergence-inventory shard was needed; no `unit_gate_shard_balance.json` row was
added because main carries 4537 weights after the `b0cf33dfcf` refresh and an
unkeyed module is not merge-blocking there.
