---
issue: 16752
summary: "The CI Engine Models drake URDF drift gate now materialises the pinned Tools tree via fetch-pinned-tools instead of relying on leftover submodule content in a reused runner workspace; adds a workflow-contract regression test"
dl_state: "in_review"
next_step: "Independent exact-head review by a non-Qwen provider, then merge queue (not self-armed)"
branch: "fix/16752-ci-engine-models-pinned-tools"
paths: ".github/workflows/ci-engine-models.yml,tests/ci/test_ci_infrastructure.py"
---
