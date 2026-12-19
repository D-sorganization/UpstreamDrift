---
issue: 15829
summary: "WP-1 replay pose contract (#15829): ui/src/replay/pose.ts parses a versioned replay_pose.v1 recording (world Z-up, m, s, unit wxyz quaternions; body.*, club and ball tracks; recorded impact frame; bind-pose offsets), samples it read-only and lands impact exactly at any playback rate, with a digest-pinned 6-frame golden fixture proving identical impact transforms at 30, 60 and 144 Hz"
dl_state: "in_review"
next_step: "Independent review of the draft PR; WP-4 avatar loader consumes sampleReplayPose and replayTransformToThree."
branch: "claude/15829-replay-pose-contract"
paths: "ui/src/replay/pose.ts,ui/src/replay/pose.test.ts,ui/src/replay/__fixtures__/golden_swing_recording.json"
---
