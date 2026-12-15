---
issue: 16755
summary: "Add hash-pinned golden JSON fixtures for the event-section impact outcome map (panel th_bba5775c13e7): live-wired deterministic export of nominal, null-space face-closure and grazing cases under a canonical float64/12-decimal quantisation, with SHA-256 tamper detection, pre-coercion bool/NaN/Inf rejection and a subprocess PyQt6-freeze guard."
next_step: "Independent non-Qwen exact-head review, then arm via safe_arm_pr.py."
branch: "lane/qwen-ud16755"
paths: "tests/unit/loop_nullspace/test_impact_outcome_map.py,tests/fixtures/loop_nullspace/impact_outcome_map_golden.json"
---

`tests/fixtures/loop_nullspace/impact_outcome_map_golden.json` pins the six
event-section outcomes of three deterministic club states (nominal straight
impact, a 2 deg null-space face-closure rotation re-anchored to its true event,
and the near-grazing contact whose linear estimate is flagged unreliable) under
`schema_version = loop_nullspace_impact_outcome_v1` with a SHA-256 over the
canonical UTF-8 envelope. Every pinned value is computed live by
`impact_outcome_map`, not transcribed, so TV-04 fails if the production map and
the artifact drift by more than 1e-12; TV-03 shows any single-field mutation —
including `units` and `panel_ref` — invalidates the pin. Floats are quantised to
12 decimals with `-0.0` normalised away so the export is byte-identical across
fresh interpreter processes (verified on this host).

The lane brief's spec listed only the two `tests/` paths, but
`scripts/ci/check_spec_freshness.py` counts `tests/` as a source prefix, so this
change fragment is the third path; no `src/`, GUI or held path is touched
(freeze UD#16492 / RM#3247 respected). The spec's literal in-process
`"PyQt6" not in sys.modules` assertion false-reds under the session conftest,
which imports sidekick UI during collection, so TV-06 follows the established
subprocess-probe pattern (tests/ui/tools/putting_analytics_gui/
test_launcher_registration.py) and checks the module's import closure in a
pristine interpreter.
