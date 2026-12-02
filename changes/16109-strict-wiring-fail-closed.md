---
issue: 16109
summary: "Make verify_strict_wiring fail closed: no config-default echo for missing spec, objective or ISP flags, and no silent Pinocchio RNEA skip in strict mode."
---

Repairs the two input-validation fail-opens that merged PR `#16104` shipped in
`src/tools/qc_gates/strict_wiring.py` (issue `#16109` fixes 2 and 3). A bare
`verify_strict_wiring()` call used to return a clean strict verdict by echoing
`StrictWiringConfig` defaults for an absent `spec`, `hand_load_objective`,
`isp_scene` (permissive `= True` default) and `isp_3d_overlay`, and
`require_ztcf_zvcf_pinocchio=False` returned `pinocchio_rnea_available=False`
without recording anything, so a skipped required check still produced an empty
`fallback_warnings`. Every observed setting is now required: a missing or
non-mapping `spec`, a missing objective or a missing ISP flag is a
`StrictWiringError` under `strict_wiring=True` and a recorded fallback warning
otherwise, and the report carries the resolved value (or `<none>`-equivalent
empties) instead of a declared default. A disabled Pinocchio requirement is
recorded in both modes.

Acceptance tests are in
`tests/unit/tools/qc_gates/test_strict_wiring_fail_closed_16109.py`, measured red
on `main` before the fix and green after; each guard was mutation-checked against
its own test (4/4 killed with attribution). Three merged tests in
`test_strict_wiring_16066.py` now pass the settings they previously omitted.

Wiring the gate into the `native_viewer_export` entry point and emitting the
telemetry sidecar from the frame loop (issue `#16109` fixes 1 and 4) is not in
this change: those edits collide with the open Epic `#16066` branches on
`cli.py` / `overlay_feed.py` and add/add on `src/tools/qc_gates/__init__.py`, so
the issue stays open for them.
