---
issue: 16309
summary: "AGENTS.md loader now refuses a link that resolves outside repo_root, closing an arbitrary-host-file read into every AI system prompt"
dl_state: "in_review"
next_step: "Independent non-Qwen exact-head review; memory_manager.load_agents_md has the same defect but is Tools-owned"
branch: "qwen/16309-agents-md-symlink-guard"
---
