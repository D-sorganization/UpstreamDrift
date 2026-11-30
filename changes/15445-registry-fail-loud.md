---
issue: 15445
summary: "Built-in hand-backend modules are now remembered only after register() returns, so one failing module no longer freezes the registry at a partial prefix; adds a retry test pair and a backend-set coverage floor guard."
dl_state: "in_review"
next_step: "Independent review by a non-Codex provider; no self-arm."
owner: "qwen-og-ud-cfcp-fixes"
branch: "qwen-og-ud-cfcp-fixes/15445-registry-fail-loud"
---
