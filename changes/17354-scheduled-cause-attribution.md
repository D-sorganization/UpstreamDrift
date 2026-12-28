---
issue: 17354
summary: "Scheduled Failure Watch now names the first failing job and step of each streaking run, so a red scheduled lane is actionable without opening the Actions tab"
dl_state: "in_review"
next_step: "Next scheduled runs (Heavy 2026-12-27, CI Standard 2026-12-28) verify whether the merged fixes clear both streaks; the weekly Heavy per-package ratchet still judges the shard union against full-suite floors (measured optimization 1.9% vs floor 49.9% on run 51513273497)"
branch: "feat/upstreamdrift-17354-slice-12250518"
paths: "scripts/ci/check_scheduled_failure_streak.py,tests/unit/ci/test_scheduled_failure_streak.py,.github/workflows/scheduled-failure-watch.yml"
---

Branch feat/upstreamdrift-17354-slice-12250518 off origin/main 77ed5b1cc522. Validation: 102 tests green (pytest + python -O), ruff check/format, mypy clean, 8/8 mutation kills, live-payload CLI repro recorded in the PR body. Blockers: none for review; the issue itself cannot close until two scheduled runs go green. Next step: owner/follow-up lane for the heavy coverage-ratchet denominator mismatch.
