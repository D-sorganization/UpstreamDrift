---
issue: 17073
summary: "Set gear=1 on every golf-swing motor so ctrlrange is the joint torque in N.m, with a physiological-limit contract test. The same ctrl now gives 15-150x less torque on those joints (2x on the shaft joints), so stored swing calibrations are invalid; the MuJoCo swing source now tops out near 22 m/s and flags an unreached target speed. The motion-matching synth oracles use a 0.1 N.m truth and a 2e-3 warm start, so their unchanged 10x progress contract holds on the pinned MuJoCo"
next_step: "Re-run the full swing-speed calibration against the corrected torque limits"
title: "Correct Golf-Model Actuator Torque Limits (UD-C-03)"
---
