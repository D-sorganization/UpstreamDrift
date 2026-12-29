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

## Find Runs by Recording

Choose **Find Runs by C3D** and select the original optical recording.
The local scan runs in the background. **Cancel** stops the search.
The results show the first ten hexadecimal characters of the file digest
so you can distinguish recordings without displaying a player filename.
The lookup uses all 64 characters and sends no recording to a server.

| Result | How to read it |
| --- | --- |
| Exact | The indexed receipt declares the selected file's SHA-256 digest. |
| Different | The receipt declares another digest. Re-exporting a recording can change it. |
| Missing capture ID | The receipt has no top-level `capture_sha256`. |
| Unverified | The receipt or its identity could not be checked. |

Only the first two groups count as comparable. For example, with 3 of
20 comparable and zero exact, 17 runs remain unresolved. Other filters
apply to the exact group. Clear a text search if its rows seem to be
missing. **Clear C3D** preserves those other filters. **Reset** clears
all filters. Reloading the ledger also discards the recording selection.

Try a bundled driver recording and then an iron recording. Check the
same file under a different name. The results should follow the bytes.
Inspect the individual verdict and model before comparing runs. Multiple
runs can fit the same swing.

### Evidence and Scope

For each row, the browser compares the local receipt bytes with the
ledger's receipt digest. It reads the capture field only from an intact
JSON object inside the workspace. A missing file, a receipt over 4 MiB,
changed content, duplicate fields or an invalid or all-zero capture digest
counts as unverified. The scan is a snapshot. Repeat it after changing
files. An unreadable selection turns off the recording filter.

The lookup assumes a trusted ledger. It cannot prove a receipt's claim,
validate C3D structure, identify a player, or link a separate sensor
stream by timing. Candidate hashes describe other artifacts. Never use
a digest match as evidence that the model fit passed.

## Outputs

| Output                | Units    | Description                                             |
| --------------------- | -------- | ------------------------------------------------------- |
| Matched Swing Records | table    | Qualified swing trajectories matching search criteria   |
| Summary Metrics       | m/s, deg | Club speed, ball speed, smash factor, launch metrics    |
| Artifact Provenance   | hash     | SHA-256 hashes of models, datasets, and solver receipts |

## Review Playback at Different Sizes

Select a run and scroll to **Visual Playback**. Drag the splitter
toward the table to compare labels on a large chart. The whole frame
stays visible inside the player. Unused space at the sides or above
and below keeps the image in proportion.

Pause a swing, drag the divider and compare the frame before resuming.
The player redraws the same decoded frame at the new size. The original
file and export size are unchanged. The timing comes from the GIF. Use
the source recording for measured event intervals.

A one-pixel file displays a placeholder message. A still image can
contain a useful picture but cannot show movement. A missing artifact
has its own message. Check the run verdict before interpreting a replay.

On a narrow pane, metrics and actions form one column. Focus the
receipt path or candidate identifier and use the arrow keys to read a
long value. Select all and copy to keep its full text for an audit.

## Method

Scans the local and shared model repository manifests and qualified baseline receipt caches. Validates data integrity against schema contracts and surfaces qualified status badges.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/proximal_distal_energy_transfer/index.html): _Proximal-to-Distal Energy Transfer_.

## Limitations

Displays precomputed records; running new optimizations requires launching the respective engine or motion matching workbench.

## See Also

- [Tour Matching Viewer](tour_matching_viewer.md)
- [Motion Matching](motion_matching.md)
- [Data Explorer](data_explorer.md)
