---
issue: 17006
summary: "ci(ci-standard): verify the shared-cache interpreter and marker on the seed host no-op path"
branch: "ci-lane-17006/verify-seed-host-noop"
paths: "scripts/ci/seed_python_tool_cache.sh,tests/ci/test_python_toolcache_seed.py"
---

The host no-op path now locates the approved interpreter through the shared selection logic, probes version and architecture against the manifest, and requires setup-python's sibling <arch>.complete marker; it copies nothing and leaves a verified cache untouched. Red-first: tests/ci/test_python_toolcache_seed.py had six failures against the unchanged script; 33 pass now, normally and under -O.
