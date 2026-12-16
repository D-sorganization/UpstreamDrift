# Club Swing Dataset \u2014 Private Payload Move (#16532)

Panel: `th_5bd525af6bbb`. Issue: #16532.

The 16 unattributed `.mat` payloads that used to live in this directory,
and the two `.MATLABDriveTag` markers, have moved to the private
`D-sorganization/UD_Capture_Data_Private` repository under
`club_swing_dataset/`, with a per-file SHA-256 provenance manifest
(`club_swing_dataset/PROVENANCE_16532.md` there). They were removed from
public `main` in the #16532 fix without rewriting git history, so earlier
commits still contain them; do not copy them back. This directory is
covered by `.gitignore` rules for `.mat`, `.MATLABDriveTag`, `.xlsx`, and
`.xls` payloads, and a repo-hygiene test enforces that no such file is
tracked here again.

No `.xlsx` or `.xls` workbook was tracked under this directory at the move
source commit (`54b244fdef9a3309c9419d5dccedfa57b923856d`); the source workbooks already live in the
private repository under `club_workbooks/`.

The MATLAB GUI scripts in this directory (`ClubDataGUI_v2.m` and the
`Old Revs/` revisions) stay public. They expect the `.mat` payloads next
to them; authorized users can place a private copy alongside the scripts
locally (the `.gitignore` rules keep it out of git). Public code and CI
must run without the payloads.

## Moved Files

| Original path (from this directory) | Bytes | SHA-256 |
|---|---|---|
| `GW_ProV1.mat` | 155432 | `02e45e5e10c2bad2147c7c124a99f1628614df24777eeceb4dded978347919f7` |
| `GW_ProV1_targetKinematics.mat` | 80488 | `c7d0b794df5aac4ff050287675a8d3c85e1e2b831eaa3d6de472cd0132681d6a` |
| `GW_wiffle.mat` | 156032 | `8fd54da2e43652cef92d1b96f62d5e5dc38f1ecf203645a1c2ac09055d8efcdc` |
| `GW_wiffle_targetKinematics.mat` | 80800 | `bf5bd188158729417f441b03a4700c7a9960cfbe2481fbf4fa09b44dc1b17e14` |
| `TW_ProV1.mat` | 156232 | `4333e813c44a5cb705d8f5b7cd2153f7208c30da940c217c63bce0329f3b409e` |
| `TW_ProV1_targetKinematics.mat` | 80904 | `477e727758d16480853e24937746313f87078ac2e3e1cfeb5f818b0663a069ec` |
| `TW_wiffle.mat` | 177632 | `c8baf80cef85c6a70e70878b903cc21fca2478f7e7a2abbda5f9c553f9940355` |
| `TW_wiffle_targetKinematics.mat` | 92032 | `493ee7fe05e542ccc94ed901028e79c98815121763dba0669428c0349a0112b1` |
| `Old Revs/GW_ProV1.mat` | 155064 | `28fa469458fa6d73250427d4ea1efc3cbd887b87755818cdce0d4c341098c2cc` |
| `Old Revs/GW_ProV1_data.mat` | 155064 | `18163b245c560ec37b924345c17496f4fa7d5d4c41fa330d6365fb65310dc4c6` |
| `Old Revs/GW_wiffle.mat` | 155664 | `3864658f24c98fdecd911d00d8a6223a098807ec8f539cf91df2dfa5f5a887ba` |
| `Old Revs/GW_wiffle_data.mat` | 155664 | `36842e3a115b7dd37ede03facc3c644380c753dfcb00be42bde5b9abf81d532e` |
| `Old Revs/TW_ProV1.mat` | 155864 | `1a8e93b047b280ed55d57ec95e28480ef56aa27f9e8988098a3d3d60e58875c8` |
| `Old Revs/TW_ProV1_data.mat` | 155864 | `c786e1ee37f5c33661eda8272a03ebcb943db77a63576bf9c5667eeb96b5648b` |
| `Old Revs/TW_wiffle.mat` | 177264 | `e8a447e4641e3b52085431ba68c678f1181e5889695bfc5f429d106e31fc2188` |
| `Old Revs/TW_wiffle_data.mat` | 177264 | `b566a422135d3e5557a30567a94ef70a65647d9a0d2a605c050137ea7ece1144` |

Plus `.MATLABDriveTag` in this directory and in `Old Revs/`.

## Replacement test fixtures (#16772)

Nothing in this directory is a loadable data payload any more. Tests and loaders that
previously expected the `.mat` files above use the documented synthetic fixture under
`tests/fixtures/club_swing_synthetic/` instead (generator, seed, source and licence are in
its `PROVENANCE.md`). No `.mat` file may be restored here; the `.gitignore` and package
exclusions listed above stay in force.
