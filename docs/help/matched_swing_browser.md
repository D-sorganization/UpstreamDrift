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

## Step Through an Animation

Choose a run with a multi-image GIF. Use the speed menu to review at
quarter, half, three-quarter or normal speed. The choice stays active
for the next animation in this browser. Slower playback changes the
delay between pictures. It adds no observations.

- Select **Previous** or **Next** to pause and move one picture. With
  the slider focused, use the arrows for one picture or Home and End
  for the first and last. Dragging pauses playback and seeks on release.
- Choose **Pin image** to pause and remember the current picture.
  Play through the movement, then select **Return to** to pause at the
  saved picture. Pinning again replaces it. Selecting another run,
  filtering the ledger or reloading clears the pin.
- Use **Play** to resume or **Restart** to return to the beginning.
  Single images and files without a known image count retain the
  original controls.

**GIF image** counts from one in the animation. An image can show a
different frame number from the source recording. For example, an
export showing every sixth measurement could place source sample 150
in GIF image 26. Exporters can skip pictures or change delays. Read the
measurement time from the source data before comparing two events.
A pin stays in memory and does not change the recording or exports.

## Limitations

Displays precomputed records; running new optimizations requires launching the respective engine or motion matching workbench.

## See Also

- [Tour Matching Viewer](tour_matching_viewer.md)
- [Motion Matching](motion_matching.md)
- [Data Explorer](data_explorer.md)
