---
issue: 15837
summary: "render_tiger_2000_comparison now consumes the frozen held-out phase annotations for the five visual-QC keyframes and verifies plus declares the sourced 975D club against the hash-pinned archive model"
dl_state: "in_review"
next_step: "non-Qwen exact-head review at the head SHA, then automerge_guard; Track C follow-through arm residual and the #16097 archive re-pin stay open"
branch: "qwen/15837-phase-club-render"
paths: "scripts/render_tiger_2000_comparison.py,tests/unit/shadow_tracker/test_tiger_render_phase_club_15837.py"
---

The five-keyframe visual QC gate still fails live (brick-claude checkpoint, main `8cafc7fb6c`): the
wrist-height hint put the early-downswing still on a frame essentially still at the top, and the
render never read `src/config/tiger_2000_heldout_phase_annotations.json`, the frozen digest-bound
ground truth for this clip. All five keyframes now come from that set, joined to rows on
`frame_sha256` with the first annotated downswing frame as onset; it falls back to the wrist-height
recipe while the set is pending or incomplete and names which path produced the sheet, and a set
citing a frame absent from the capture aborts instead of falling back. Per-frame phase labels stay
derived (they are fitter inputs), so the pinned fit and hashes are untouched.

The 975D club from #16098 is loaded and compared: the unpacked model digest is verified against the
digest `review_pose.json` is bound to and against the scorecard gate pin, and the receipt carries
the sourced 975D against the club the archive really carries, with measured divergence. Nothing was
re-pinned and no tolerance, gate or threshold changed -- the fit is hash-bound to the pinned club,
so #16097 item 3 stays open on the steel shaft-material gap and the Track C follow-through residual
is a follow-up. Validation: 9 red-first unit tests green on py 3.13.5 and ruff clean;
`tests/unit/shadow_tracker` passes except a pre-existing host-only failure in
`test_track_a_pose_pipeline.py` (asserts `av` absent; av 19.0.0 is installed; not in this diff).
