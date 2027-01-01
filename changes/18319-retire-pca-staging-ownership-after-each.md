---
issue: 18319
summary: "Retire PCA staging ownership after each successful publication rename"
---

## Consumed Staging Ownership

Remove each staging entry immediately after its successful rename. Cleanup
therefore preserves another invocation's file at a reused staging pathname,
both after successful publication and when the remaining table rename fails.

TDD: all three new deterministic synthetic interleavings failed before the
repair. The focused PCA suites and required unit scope pass after the repair;
no private captures or physical/render qualification evidence is claimed.
The pinned Tools source was exported with git archive, without submodule
commands. Design-manual governance retains its inventory-partial status.

Branch: codex-repair-18417-v4/fix, pushed to claude/pca-video-18319 for PR #18417.
The commit is the PR head recorded in the implementation handoff comment.
Next step: independent exact-head review and independent arming before the
05:00 PT morning-render deadline. This repair session must not review, arm,
or merge the PR. The required scripts.pre_pr module is absent in this repo.
