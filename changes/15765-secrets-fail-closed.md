---
issue: 15765
summary: "Fail the detect-secrets step closed: a scanner crash, unreadable report, or unreadable target now fails instead of reporting zero secrets. An in-process driver also skips zero-byte files (detect-secrets 1.5.0 crashes on them) and never builds a scanner command line, fixing the merge-queue eviction of #16409."
dl_state: "in_review"
next_step: "Merge the PR after CI."
owner: "deepseek"
branch: "deepseek/ud15765-ci-honesty"
paths: ".github/workflows/ci-standard.yml,scripts/ci/count_detect_secrets.py,scripts/ci/scan_detect_secrets.py,tests/ci/test_ci_guard_failures_15765.py"
---
