---
issue: 17476
summary: "Infer default skeletons for marker/keypoint sources and pass joint-space trajectories through scaling/IK so MotionPipeline runs end to end on every loadable bundled golden file."
---

MuJoCo tracking now interpolates the accelerations produced by the sampled
torques and computes the applied torque at each simulated pose. Semi-implicit
Euler steps keep the torque and pose aligned. The feedback metric includes
the full correction to linearly interpolated torque. BVH offsets retain their
source units, so a successful rollout does not establish physical calibration.
