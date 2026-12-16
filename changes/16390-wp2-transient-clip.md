---
issue: 16390
summary: "WP-2 transient trimmed-clip handling: clips live only in a private 0o700 temp dir for one processing call, are always deleted, outputs may not reference them, and only a SHA-256 receipt survives (policy from transient_clip_settings.json)"
next_step: "Wire process_transient_clip into the WP-2 route in src/api/routes/motion_capture.py once the RTMPose seed lands"
branch: "claude/16390-wp2-transient-clip"
paths: "src/motion_capture/transient_clip.py,src/motion_capture/transient_clip_settings.json,tests/motion_capture/test_transient_clip.py"
---
