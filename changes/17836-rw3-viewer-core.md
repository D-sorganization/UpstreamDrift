---
issue: 17836
summary: "Add zero-dependency offline RW3 viewer core engine and unit tests (PR 1 of #17836)"
next_step: "Land PR 2: single-file offline HTML bundle + build script + Playwright desktop/mobile E2E + quick-start and AI-agent guides linked from docs/motion_pipeline/formats.md"
branch: "ct-agy-ud17836-e2e/rw3-viewer-core"
paths: "src/motion_capture/rw3_viewer/core.mjs,tests/unit/motion_capture/test_rw3_viewer_core.py"
---

PR 1 of #17836 (Refs #17412, #17564). Adds zero-dependency ES module core (parser, integrity summary, direction cosine Z = X x Y, 3D projection, 3D speed, channel stats, RFC 4180 CSV/JSON export, synthetic demo swing) with TDD unit tests under 500 LOC.
