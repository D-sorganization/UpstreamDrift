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

## Review Playback at Different Sizes

Select a run and scroll to **Visual Playback**. Choose **Player height**
to reserve 240, 320, 480 or 800 logical pixels. Start at 320. To examine
labels on a large chart, choose a taller player and drag the splitter
toward the table. The whole frame stays visible inside the player.
Unused space at the sides or above and below keeps the image in proportion.

Pause a swing, drag the divider and compare the frame before resuming.
The player redraws the same decoded frame at the new size. The setting
lasts while the browser stays open. The original file and export size
are unchanged. The timing comes from the GIF. Use the source recording
for measured event intervals.

A one-pixel file displays a placeholder message. A still image can
contain a useful picture but cannot show movement. A missing artifact
has its own message. Check the run verdict before interpreting a replay.

On a narrow pane, metrics and actions form one column. Focus the
receipt path or candidate identifier and use the arrow keys to read a
long value. Select all and copy to keep its full text for an audit.

## Method

Scans the local and shared model repository manifests and qualified baseline receipt caches. Validates data integrity against schema contracts and surfaces qualified status badges.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/proximal_distal_energy_transfer/index.html): *Proximal-to-Distal Energy Transfer*.

## Limitations

Displays precomputed records; running new optimizations requires launching the respective engine or motion matching workbench.

## See Also

- [Tour Matching Viewer](tour_matching_viewer.md)
- [Motion Matching](motion_matching.md)
- [Data Explorer](data_explorer.md)
