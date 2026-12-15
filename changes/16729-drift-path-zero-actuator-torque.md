---
issue: 16729
summary: "DriftControlDecomposer zeroes actuator torque for the drift path instead of commanding ctrl=0"
---

`_compute_drift_acceleration` commanded `ctrl = 0` and read `data.qacc`, which is a
zero-torque drift only for torque-source actuators (`<motor>`). A
`<position>`/`<velocity>` servo still emits `kp*(ctrl - (q - q0)) - kv*qdot` at
`ctrl = 0`, so its holding torque was attributed to the passive drift term and
Guideline F superposition broke (residual ~9e2 on a two-link servo fixture). The
drift forward passes now run with `mjDSBL_ACTUATION` set and the model's previous
flag word restored afterwards, which is the zero-torque condition the drift term
is defined against.
