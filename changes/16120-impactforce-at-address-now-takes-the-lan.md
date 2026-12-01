---
issue: 16120
summary: "ImpactForce.at_address now takes the lane calibrated ground plane and rejects a replay ball whose implied tee height leaves the legal range 0 to 101.6 mm, naming the measured height; pipeline replay passes lane.ground.height_m and the same-input closed loop resolves contact.ground.height_m from the run spec, refusing an uncalibrated plane (TDD, bounds mutation-probed)"
dl_state: "in_review"
next_step: "Independent exact-head review by a non-Qwen provider, then arm via automerge_guard"
branch: "qwen/16120-ball-tee-contract"
---
