---
issue: 17305
summary: "AIAssistantPanel attaches the launcher Sidekick action service, declares its actions on the real send path and runs the tool calls the model makes; three panel-wiring unit tests retired from the gate quarantine"
dl_state: "in_review"
next_step: "Verify the bounded panel tool loop through independent review and CI."
branch: "feat/upstreamdrift-17305-slice-12242113"
---

Post-dequeue verification head: the packet-037 tool-gating fix landed after an operator dequeue of the queued head, so this commit exists to bind a fresh exact-head review to a head committed after that dequeue.
