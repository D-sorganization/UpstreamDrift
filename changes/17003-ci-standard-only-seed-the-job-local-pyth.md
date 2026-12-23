---
issue: 17003
summary: "ci-standard only: seed the job-local Python tool cache from the runner cache by copy/reflink, validated against a manifest and published atomically, failing closed with a prerequisite message"
branch: "fix/toolcache-hardlink-seed"
paths: ".github/workflows/ci-standard.yml,scripts/ci/seed_python_tool_cache.sh,scripts/ci/python_toolcache_seed_manifest.txt,tests/ci/test_python_toolcache_seed.py"
---
