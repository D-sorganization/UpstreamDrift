---
issue: 16113
summary: "PR-1 of 16112: stature-scaled GripSpec landmarks and seating lines, bounded roll-independent wrist-set prior, generic weak/neutral/strong overlap presets with address V-rays measured against chin and right-eye landmarks"
dl_state: "in_review"
next_step: "independent exact-head review, then automerge_guard; PR-2 16114 consumes the landmark set for the curl builders"
branch: "qwen/ud-16113-grip-foundation"
paths: "src/shared/python/grip_spec/landmarks.py,src/shared/python/grip_spec/wrist_set.py,src/shared/python/grip_spec/overlap.py,tests/unit/grip_spec"
---

Branch qwen/ud-16113-grip-foundation. Validation: 140 grip_spec unit tests green (5 new files, 108 new cases, TDD red first), 9/9 mutation sweep caught with green baseline, ruff check+format clean, pinned pre-push mypy hook clean, divergence inventory regenerated. Blockers: none for review. spec_sha256 for legacy and neutral specs is pinned unchanged by test, so PR-1 ships no match-affecting behaviour.
