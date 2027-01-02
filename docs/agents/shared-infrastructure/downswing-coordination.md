## Downswing Coordination

`src/shared/python/motion_matching/turn_replay.py` (#17596) owns the local `downswing-turns/1` projection. Reuse `capture_turn_inputs` for native-world events and `marker_turn_lines` with zero body gap filling. The Motion Capture viewer checks this projection in `ui/src/components/analysis/coordination/trajectory.ts`. See `docs/motion_capture/downswing_turns.md` for example regeneration and clock conventions.
