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

## Find Runs by Recording From Python

The run list has no control for this lookup. Call it from Python to find
the runs whose receipts name an original C3D recording:

```python
from pathlib import Path
from threading import Event

from src.tools.matched_swing_browser.capture_lookup import find_capture
from src.tools.matched_swing_browser.model import MatchedSwingBrowserModel

model = MatchedSwingBrowserModel()
result = find_capture(
    model.repo_root, Path("data/C3D_TA_Driver.c3d"), model.load_ledger(), Event()
)
```

| Field         | How to read it                                                      |
| ------------- | ------------------------------------------------------------------- |
| `matches`     | Rows whose receipt declares the SHA-256 digest of this file         |
| `different`   | Receipts that declare another digest; a re-export can change it     |
| `unspecified` | Receipts with no top-level `capture_sha256`                         |
| `unverified`  | Receipts that are missing, changed, malformed, or larger than 4 MiB |

Only the first two groups are comparable, so zero matches does not show
that no run used the recording. The lookup follows the file's bytes, not
its name, and sends nothing to a server. Set the event from another
thread to cancel.

The lookup trusts the ledger. A match does not validate the C3D
structure, identify a player, or show that the model fit passed. Check
the run verdict separately.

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
