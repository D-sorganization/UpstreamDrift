---
issue: 18279
summary: "Add scripts.showcase_videos: overlay helpers and one command that lists or renders the golfer videos from rendered frames and writes a manifest."
---

PR #18404 encoding repair: golfer builds now require successful ffmpeg/libx264
encoding with yuv420p, CRF 16 and faststart before promotion. Missing encoders,
encoding errors, timeouts and MPEG-4 fallback leave no success manifest or
promoted video. Raw RGB frames use temporary disk with bounded memory.
Regression tests cover those failures and explicit encoding options; a real
synthetic MP4 is fully decoded, checking H.264, dimensions, count, yuv420p and
faststart. Blender and package visual acceptance remain outside this repair.
