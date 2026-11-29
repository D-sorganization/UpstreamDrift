---
issue: 15522
summary: "Make the tour-matching viewer transport pause click race-free in the headless GUI e2e journey"
dl_state: "in_review"
next_step: "Review and merge the #15522 e2e transport pause guard (Refs #15522, follow-up to #15703)"
branch: "qwen-og-ud-dirty/15522-transport-pause-race"
paths: "tests/tools/tour_matching_viewer/test_gui_e2e_15522.py,tests/unit/tools/test_tour_matching_viewer_playback.py"
---

# Tour-Matching Transport Pause Click Was Timing-Dependent

`tests/tools/tour_matching_viewer/test_gui_e2e_15522.py::test_launch_open_scrub_camera_and_play`
failed intermittently in `unit-test-gate (1/3)` on unrelated PRs (seen on #16027 on
2026-11-29) with `assert not transport.timer().isActive()` -> `assert not True`.

## Root Cause

`PlaybackTransportControls._advance` calls `pause()` when the timeline completes, and
`_toggle` is `pause() if isActive() else play()`, with `play()` resetting to the start when
`current_time_s >= duration_s`. The synthetic archive spans 2.0 s, so on a loaded xdist
worker `qtbot.waitUntil(lambda: viewer.current_frame > 0, timeout=5000)` can return only
after playback has already finished. The second button click then _restarts_ playback
instead of pausing it, and the assertion fails on a transport that was never playing.

## Change

- The e2e journey now asserts the play click started the transport, and re-arms through the
  button if the timeline completed while waiting, so the following click always exercises the
  pause path rather than the restart path. Behaviour under test is unchanged.
- `tests/unit/tools/test_tour_matching_viewer_playback.py` pins both halves deterministically
  (completed transport restarts on click; a playing transport pauses on click), so the guard is
  covered without relying on worker timing.

Follow-up to #15703, which closed the launcher-drift and xdist-crash halves of the same gate.
