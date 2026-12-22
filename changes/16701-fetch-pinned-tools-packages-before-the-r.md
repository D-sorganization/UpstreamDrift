---
issue: 16701
summary: "Fetch pinned Tools packages before the realtime soak lane installs the project, emptying the install-gap ledger, and declare the soak runner label plus SOAK_RUNNER_AVAILABLE in the actionlint config so the now-modified workflow clears the lint gate, quoting its GITHUB_PATH append and grouping its step-summary appends per shellcheck"
---
