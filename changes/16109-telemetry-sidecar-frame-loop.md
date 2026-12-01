---
issue: 16109
summary: "Strict native_viewer_export runs now emit the qc_telemetry.v1 per-frame sidecar from the real MuJoCo worker loop, recording the post-projection grip-closure residual, clip time, ISP usability and observed strict-wiring flags; ships the qc_gates package facade with its launcher-registry exclusion paired in the same change."
dl_state: "in_review"
next_step: "Independent non-Qwen exact-head review of qwen/16109-telemetry-sidecar; resolve the qc_gates/__init__.py add/add with held lanes 16101/16103 at whichever merge order occurs."
owner: "qwen"
branch: "qwen/16109-telemetry-sidecar"
---

Branch qwen/16109-telemetry-sidecar; item 4 of 16109 only (items 1-3 merged via 16119/16125). Red proof: acceptance test fails on pre-change main head ae17d14085 (WorkerJob has no telemetry seam; StrictWiringReport no to_flags) and write_telemetry_sidecar has exactly one occurrence (its def) in src at 3f429ab7b612. Green: 55 tests across telemetry/e2e-grip/strict-entry/runner-cli/history-wiring plus tests/config registry gate. Blockers: none for CI; known add/add vs open 16101/16103 on the qc_gates package init file, and core.py hunk overlap vs open 16110/16111.

Repair round 2 (head e6124d0aea7): repo-structure-gates ejected because core.py reached 1218 lines against the 1200-line file-size budget; the telemetry seam fields, its construction guard, the one-sidecar reset and the display-flag bool guard moved verbatim into src/tools/native_viewer_export/settings_guards.py, which ExportSettings now inherits (pure relocation, no behavior change; 71 local tests incl. the real MuJoCo sidecar acceptance test and every TypeError case green).

Repair round 3 (head 5b943fb886e): the full-tier unit-test-gate (the older head had only exercised the 8-module fast tier) flagged this PR's own gap - the qc_gates registry exclusion needs a src/config/capability_migration.json record (tests/config/test_capability_migration_coverage.py, test_research_capability_lifecycle.py); the library record was added, the ORG-01 baseline docs regenerated with scripts/generate_capability_baseline, and origin/main 87818e141a3 merged in so main-side club_models.py docstring lines stop being attributed to this diff (the merged #16098 club partition keeps all 34 acceptance tests green).
