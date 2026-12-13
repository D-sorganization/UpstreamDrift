---
issue: 16525
summary: "Add deterministic five-keyframe QC selection and labelled fit-still export for NecroMatcher."
branch: "feat/16525-five-keyframe-qc"
paths: "src/shared/python/workspace/necromatcher_qc_stills.py,src/shared/python/workspace/__init__.py,tests/unit/workspace/test_necromatcher_qc_stills.py,docs/evidence/necromatcher_qc"
---

Selector and labelled export implemented with the existing stills path unchanged; contact-sheet evidence generated from the synthetic five-frame fixture. Focused workspace tests, ruff and isolated mypy pass. PR opened ready for review; not armed.
