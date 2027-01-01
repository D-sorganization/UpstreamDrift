---
issue: 18053
summary: "Separate Help and Close mouse delivery in the offscreen OpenSim test and verify that the modal guide accepts the Close click."
owner: "codex"
branch: "codex/18053-opensim-help"
---

The mouse test uses QDialog.open for asynchronous modality. Keyboard coverage retains QDialog.exec. Check the hosted Linux unit shard for recurrence of the native crash.
