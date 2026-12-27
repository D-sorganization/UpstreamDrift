---
issue: 17252
summary: "Fail Jobs Cleanly on Uncaught Runner Exceptions in Sequential Worker"
---

## Handoff

Branch: `fix/training-controller-main-052`; PR: #17522; commit: see Git history.
Added `Scheduler.fail()` and `Scheduler.run_job()`, and hardened
`Scheduler.collect()` so unexpected exceptions from a driver or runner outside
`InProcessDriver._RUNNER_FAILURE_TYPES` are logged, recorded as `FAILED` with
the exception type and message on the job record, and allow the sequential
`LocalTrainingController` worker thread to survive and advance the queue.
Timeout errors raised by `driver.result(timeout=...)` while the handle is not
yet `FINISHED` still propagate and leave the job `RUNNING`.

Next step: independent exact-head review. No self-approval, arming or merging.
