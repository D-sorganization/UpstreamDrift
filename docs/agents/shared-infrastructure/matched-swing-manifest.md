## Matched-Swing Manifest

Use `motion_datasets.matched_manifest.MatchedSwingManifest.model_validate_json`
for a strict `matched_swing_v1` trial snapshot. Each SHA-256 identifies bytes
within the authorized partition. MultiSenseGolf requires a separate native
10 Hz insole object alongside 96 Hz C3D. Other sources without insoles use
explicit null. Missing IK or FD states also use null. Body showcase eligibility
requires body IK and C3D round-trip passes. Verify bytes, rights and each
requested output independently before use.
