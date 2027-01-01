---
issue: 18407
summary: "Check Ball, Tee and Clubhead Geometry at Address"
---

CI repair: classify the synthetic address tests as unit tests and use a valid
hyphenated change-fragment filename. The showcase helper remains a script;
the PR title describes that scope. No modeling behavior changes.

Review repair: reject malformed and non-finite ball centres before geometry
calculations. Require the ball centre within the clubhead's world-space vertical
span, using the existing 1 micrometre roundoff allowance. This is a bounding-box
picture check, not face-contact, physical, or render acceptance. Synthetic
regressions cover both validators, every non-finite coordinate, malformed
shapes, both clubs translated vertically by +/-1 m, and vertical-bound edges.
