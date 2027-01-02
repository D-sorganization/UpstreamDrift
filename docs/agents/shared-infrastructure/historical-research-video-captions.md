### Historical Research Video Captions

`workspace.CaptionOverlayOptions` is the SDK-free, versioned display recipe
owned by `workspace/necromatcher_caption.py`. Pass its optional `caption_overlay`
keyword to `workspace.export_fit_video` or `workspace.NativeVideoSession.submit`
to reuse measured compact research captions in the existing exporter/worker.
Omitted options preserve legacy captions; enabled manifests authenticate source
dimensions, rational PTS, qualification and complete semantic/layout records.
See [Compact Research Captions](../../development/necromatcher-compact-captions.md).

`motion_matching/golfer_swing_schema.py` loads per-golfer swing profiles, resamples
swings by phase and finds roster clones; `golfer_swing_solver.solve_golfer_swing`
(MuJoCo) solves a swing from a profile, which is an estimate and not a capture (#16432).
`load_golfer_swing_snapshot` refuses a file holding another golfer and returns the profile
with the hash of the bytes read. Impact is the simulated face/ball contact
(`legend_swing_replay.locate_ball_contact`), never peak speed; a miss raises `BallMissError`.
Hand-written values use the `authored-estimate` evidence tier, never a calibrated one.
