---
issue: 18319
summary: "Validate PCA timeline positions and timesteps before model loading; stage video and JSON together and roll back failed publication for safe retries."
---

## Review Repair

Native positions must be finite JSON numbers within the bundle before rounding;
timesteps must be finite, positive numbers rather than booleans or strings.
Video and JSON outputs are staged before publication. A failed rename rolls
back this invocation's published outputs and permits a retry, while preserving
a table created by another invocation.

Synthetic regression evidence: 22 failures before the repair; the final focused
PCA suite passes 102 tests. The optional MuJoCo renderer module is skipped in
the local test environment because MuJoCo is unavailable. Fractional holds,
both publication failures, retry, and foreign-output preservation have pure
synthetic coverage. No physical or real-render acceptance is claimed.
