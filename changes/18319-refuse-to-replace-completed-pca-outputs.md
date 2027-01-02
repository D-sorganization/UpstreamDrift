---
issue: 18319
summary: "Publish PCA video and loadings table without replacing existing files"
---

## No-Clobber Publication

`Path.rename` silently replaces an existing file on Unix, so a delayed
invocation could overwrite another invocation's completed MP4 and JSON. Each
output is now published with a hard link, which atomically refuses an existing
destination. A file system without hard links raises `OSError` and publishes
nothing.

TDD: three deterministic synthetic regressions (a final MP4 or JSON created
after preflight, and a competing invocation completing during loading) failed
on native Linux before the repair. Existing publication tests keep their
assertions; their fault injection moved from `Path.rename` to the new calls.
Synthetic data only; no render, capture or physical qualification is claimed.
