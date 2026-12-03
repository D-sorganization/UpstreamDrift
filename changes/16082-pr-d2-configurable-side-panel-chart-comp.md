---
issue: 16082
summary: "PR-D2: configurable side-panel chart compositor consuming the frame-keyed Law-of-Demeter DTO - user-selected force/torque/velocity series overlaid across MacKenzie-Nesbit and club-based frames beside the 3D video, synced playhead, vector legend, NaN gaps where isp_valid is false"
dl_state: "in_review"
next_step: "non-Qwen exact-head review of PR-D2, then PR-D1 wiring into core.py/cli.py (this lane is file-scoped to side_panel_compositor.py only)"
branch: "qwen/16082-pr-d2-side-panel"
paths: "src/tools/native_viewer_export/side_panel_compositor.py,tests/unit/tools/native_viewer_export/test_side_panel_compositor.py"
---

Branch qwen/16082-pr-d2-side-panel. Validation: 22 new unit tests green on py -3.12 (TDD red first), ruff check+format clean, pre-commit mirrors-mypy hook Passed, check_lod.py clean no-growth, check_dry_duplication_gate.py no new duplicate growth, 31 sibling compositor/inset_strip tests still green. Blockers: none for review; the panel has no production caller yet because core.py/cli.py belong to PR-D1. Next: non-Qwen PASS at the head SHA, then automerge_guard.
