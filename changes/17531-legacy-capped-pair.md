---
issue: 17531
summary: "Reproduce the neutral 14 mm legacy hand pair on the tapered butt cap and verify both hands use the requested grip."
next_step: "Keep the production cap setting and pose thresholds unchanged pending #15185."
branch: "codex/17531-legacy-capped-pair"
---

Run python -m scripts.render_hand_backend_roll_evidence --legacy-capped-pair --output-dir docs/development/full_body_models/evidence/hand_backends/legacy_capped_pair. Clearances measure visual vertices only.
