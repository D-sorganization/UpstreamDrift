---
issue: 17343
summary: "Verify the starting shaft bend and both rate samples before a grip-driven flex sweep."
next_step: "Keep reference-arc sensitivity and physical validation separate under #17197 and #15684."
branch: "codex/17343-static-shaft-equilibrium"
---

Run the grip-driven shaft and flex-sweep unit tests. The fallback uses the existing angular tolerance and refuses unbalanced starts.
