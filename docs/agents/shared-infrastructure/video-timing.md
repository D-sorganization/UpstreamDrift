### Video Timing

`src/shared/python/video_timing/` — time-based frame selection for every video export (GCV-14, #11720).

- `FrameSchedule` — frame `j` shows the swing at `t0 + j * speed / fps`; coarse source steps are interpolated (linear joints, `slerp` for free and ball quaternions found by `quaternion_groups_from_model`).
- `speed_suffix` (`_1x`, `_0p5x`, `_0p25x`) and `DEFAULT_FPS` = 60, `MAX_SPEED` = 4. `stride_for_speed` exists only for the deprecated `--stride` alias.
