# Finger Clamp Controller Interface

HRG-GB7 (#15131): a pluggable per-finger clamp controller in
`src/shared/python/grip_control/`. Each segment clamps onto the grip with a
provider-resolved force limit (newtons; default `"unlimited"` from the
`GripSpec` force provider, preserving legacy behaviour). When the required
holding force exceeds the limit, the segment releases through the GB5b
hysteretic state machine and applies zero force. Nothing is welded and no
physiological force value is claimed.

Controllers swap by registry name (`constant_squeeze`, `pd_closure`,
`impedance`, `mujoco_pd`) behind the `FingerClampController` protocol
(`reset` / `command` / `status`). The MuJoCo reference implementation sets
per-segment actuator `forcerange`/`ctrlrange` from the resolved limits and
fails closed on unsupported engines; the capability inventory lists it for
the MuJoCo Shadow/Allegro lab fixture only. See
`tests/unit/grip_control/test_finger_clamp_controller.py`.
