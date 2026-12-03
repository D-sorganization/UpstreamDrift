---
issue: 16082
summary: "Tracking references cross the ball impact with the exact impulse ramp dv = P J^T p (fixed point on the smoothed pre-contact state) instead of a split low-pass; runs without a usable impulse are smoothed continuously and the receipt records why. Opt-in via --impulse-ramp (#16131 review: the capture-timed ramp leads the plant latch ~7.5 ms); off keeps the capture split"
---
