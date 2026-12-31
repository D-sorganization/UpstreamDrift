# WP-4 Replay Render Evidence (#15829)

Shows that `Scene3D`'s `replay` branch loads a skinned GLB through `useGLTF`, poses it from a recording and follows it. `manifest.json` records the SHA-256 of the bundle, recording, GLB and every image, plus the UI commit, camera pose, exposure, tone mapping and telemetry of each shot.

```bash
python docs/development/graphics-15829/wp4-replay/build_inputs.py OUT_DIR
node docs/development/graphics-15829/wp4-replay/capture.mjs OUT_DIR
```

The first command needs MuJoCo and the `vendor/ud-tools` submodule. The second needs `npm ci` in `ui/` and a Chromium (`CHROMIUM_PATH`). The GLB and recording are scratch files and rebuild byte for byte, so only their hashes are committed.

## What Separates the Loader Run

- The `rig-*` runs fetched the GLB with the recorded hash. They draw its three skinned meshes, and every bound node is within 1 µm of the recording.
- The `markers-1280` run used the same recording and camera without an avatar. It never requested the GLB and has no skinned mesh.
- `capture.mjs` exits nonzero if any of those checks fails or if two images match.

## Limits

- These images replace the `strip-rig` set on `codex/15829-renders`. Its temporary GLBs were not kept, so their hashes, camera and exposure cannot be recovered.
- Motion is the bundle's `reference_q`, sampled every 10 ms plus the five event frames, with the trail hand seated by the exporter. It is a kinematic replay, not a dynamics result.
- The bundle has no ball. The one shown is synthetic and never moves.
- MuJoCo skin vertices with more than four influences keep the largest four, because glTF skins use four per set.
- Materials are plain colors under the existing scene lights, which wash out the light clothing. Lighting belongs to WP-7.
- `softwareFpsNotATarget` is SwiftShader on a shared CPU. The 60 and 30 FPS targets are still unmeasured on real hardware.
- `replay` has no production caller yet.
