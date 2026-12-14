---
issue: 16390
summary: "WP-3 publication slice: wrap a triangulated take into an affinedrift/mocap-publication-projection/v1 manifest that refuses closed ADR-0001 release gates, synthetic origins and empty takes, pins every link to a full commit sha, binds every artifact to a declared run identity, requires a declared qualification protocol run, and locks the sanitized derived-kinematics bytes by sha256; no camera identity crosses the boundary."
dl_state: "in_review"
next_step: "Re-review of the publication-projection PR after the run-identity and qualification-gate fixes; IK/inverse-dynamics wiring remains open in epic #16390"
branch: "feat/16390-wp3-publication-projection"
---

Model: qwen/qwen3.8-flash
