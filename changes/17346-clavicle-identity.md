---
issue: 17346
summary: "Check that each shoulder link owns exactly one correctly named clavicle before auditing trunk mass or volume."
branch: "codex/17346-clavicle-identity"
---

Both audits now reject duplicate or misplaced clavicles. Valid subjects retain the same mass and volume results.
