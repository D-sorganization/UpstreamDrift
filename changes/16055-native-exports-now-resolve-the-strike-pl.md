---
issue: 16055
summary: "Native exports now resolve the strike-placement contact instant from the top of the backswing when a bundle records no impact time, and a delivered strike becomes the export's contact instant (card, strip cursor, hold and flight). A tee-held pass - the committed driver_v2 demo swing, whose face never comes below 0.20 m and misses the ball by 90 mm at the legal tee ceiling - stays an honest miss record. The demo swing's missing lead-side GRF/CoP shift was diagnosed as motion data, not display: the source run's own recorded CoP is itself trail-dominant at delivery (CoP +0.30 m toward the trail foot, net 0.38 BW, lead spheres unloaded), which the replay reproduces; the run's brief 1.14-1.20 s lead excursion (-0.10 m) is not carried by the committed rollout, and full lead-side pressure delivery stays with the forward-dynamics matching epic."
dl_state: "in_review"
next_step: "Independent exact-head review (another provider); full lead-load delivery stays with the forward-dynamics matching epic, #16055 kept open."
branch: "qwen/16055-ball-grf"
---
