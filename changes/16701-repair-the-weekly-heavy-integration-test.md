---
issue: 16701
summary: "Repair the weekly Heavy Integration Tests install by materialising the pinned Tools roots, and add a Scheduled Failure Watch lane that files one issue when any workflow fails two consecutive scheduled runs and withholds the all clear when a lane's sweep fails."
dl_state: "in_review"
next_step: "Land the PR, then wait for one green scheduled heavy run before closing 16701."
branch: "fix/16701-scheduled-failure-watch"
paths: ".github/workflows/heavy-tests-opt-in.yml,.github/workflows/scheduled-failure-watch.yml,.github/WORKFLOWS.md,scripts/ci/check_scheduled_failure_streak.py,tests/ci/test_heavy_workflow_install.py,tests/unit/ci/test_scheduled_failure_streak.py,tests/unit/repo_hygiene/test_hygiene_guards_run_in_ci.py,docs/workflows/workflows.md"
---
