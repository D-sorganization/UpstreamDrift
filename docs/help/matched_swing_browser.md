---
title: Matched Swing Browser
tile_id: matched_swing_browser
status: active
---

# Matched Swing Browser

## Purpose

The Matched Swing Browser catalogs, filters, and previews certified swing trajectories across the entire fleet of physics engines and biomechanical humanoids. It serves as the primary library for exploring precomputed forward-dynamics and inverse-kinematics solutions.

## Inputs

| Input           | Units    | Description                                               |
| --------------- | -------- | --------------------------------------------------------- |
| Filter Criteria | metadata | Engine selection, player category, club type, swing speed |
| Search Query    | string   | Identifier, player name, or experiment tags               |
| Sort Attribute  | key      | Peak speed, impact consistency, or parity score           |

## Outputs

| Output                | Units    | Description                                             |
| --------------------- | -------- | ------------------------------------------------------- |
| Matched Swing Records | table    | Qualified swing trajectories matching search criteria   |
| Summary Metrics       | m/s, deg | Club speed, ball speed, smash factor, launch metrics    |
| Artifact Provenance   | hash     | SHA-256 hashes of models, datasets, and solver receipts |

## Method

Scans the local and shared model repository manifests and qualified baseline receipt caches. Validates data integrity against schema contracts and surfaces qualified status badges.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/proximal_distal_energy_transfer/index.html): *Proximal-to-Distal Energy Transfer*.

## Limitations

Displays precomputed records; running new optimizations requires launching the respective engine or motion matching workbench.

## Save One Swing Image

1. Select a run with a visible GIF. Check the verdict and whether the
   picture includes names or other sensitive labels before sharing it.
2. Choose **Save Image** under **Actions & Viewers**. Playback pauses.
   The suggested PNG filename counts pictures from one in the GIF.
   A frame number drawn inside the image can refer to a different clock.
3. Pick a new filename on a local drive. The export uses a temporary
   file and requires a filesystem that supports hard links. Existing
   files are never replaced. The GIF remains paused if you cancel.

The button is unavailable for a missing source or one-pixel placeholder.
If the source changes, reload the ledger before trying again. Keep
Pillow installed for image decoding.

The export uses the original GIF dimensions and the same Pillow reader
as the web frame service. It excludes the surrounding desktop and adds
no paths or ledger fields. Labels already drawn into the chart remain.
The Qt preview and Pillow can render a small number of pixels differently.
The PNG contains a rendered animation image. Keep the source measurements
and verdict with your lesson notes.

## See Also

- [Tour Matching Viewer](tour_matching_viewer.md)
- [Motion Matching](motion_matching.md)
- [Data Explorer](data_explorer.md)
