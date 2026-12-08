---
issue: 15765
summary: "Fail the detect-secrets step closed: a scanner crash or unreadable report now fails instead of reporting zero secrets."
dl_state: "in_review"
next_step: "Merge the PR after CI."
owner: "deepseek"
branch: "deepseek/ud15765-ci-honesty"
paths: ".github/workflows/ci-standard.yml,scripts/ci/count_detect_secrets.py,tests/ci/test_ci_guard_failures_15765.py"
---
