---
issue: 12723
summary: "NSX-94 report now records qualified/NOT_QUALIFIED frame accounting per engine, with the MyoSuite row regenerated on the pinned elbow at the #13717 torques (2/5/200 N m)."
title: "NSX-94: Flag Every Swept Frame in the Co-Contraction Trade-Off Evidence"
owner: "qwen"
branch: "oll/12723-nsx94-variance-curve"
paths: "src/shared/python/loop_nullspace/nsx94_tradeoff_report.py,tests/unit/loop_nullspace/test_nsx94_engine_tradeoff_report.py,docs/research/loop_nullspace/evidence/nsx94_cocontraction_tradeoff.json"
---

The NSX-94 evidence bundle listed only the frames that qualified, so a frame
whose reserves carried the load disappeared instead of being flagged. Each
entry now carries `frame_accounting`: one row per swept net torque with the
sweep's own status and, for a `NOT_QUALIFIED` frame, its reasons. The validator
fails closed when accounting is absent, repeats a torque, omits the reported
frame from the `COMPUTED` rows, or drops the reasons of a flagged frame.

The `myosuite` row is regenerated on the pinned `myoelbow_1dof6muscles` model at
the three frames #13717 exercised: 2 N m and 5 N m are `COMPUTED` (traces
unchanged bit-for-bit), 200 N m is `NOT_QUALIFIED` because the reserve fraction
is 0.73. The `opensim` traces are untouched; its accounting stays at the single
reported frame until an OpenSim 4.6 host regenerates that row.

Refs #12723 (report form and the constructed-vs-published elbow remain owner
decisions; EMG stays deferred under DV-12554).
