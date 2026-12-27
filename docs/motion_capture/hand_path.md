# Compare Hand Paths

Use this report to investigate a specific question. How does a path change when the observer moves with the golfer’s waist? The two cameras rotate together and use the same scale. The distance readout is three-dimensional and stays the same as the camera or origin moves.

## Create a Local Replay

Start with at least two `GolfTrajectory` records containing measured positions in metres. Supply names for the two distal sites, two feet, waist, upper body and head. Each source needs a distinct display name, the correct up axis and its own stance and event indices. This example assumes that the chosen hand points are wrist observations.

```python
from pathlib import Path

from src.shared.python.biomechanics.hand_path import HandMarkers, hand_path
from src.shared.python.biomechanics.hand_report import hand_html


def export_hand_paths(recordings):
    sites = HandMarkers(
        left="left_wrist",
        right="right_wrist",
        left_foot="left_ankle",
        right_foot="right_ankle",
        waist="waist",
        upper="upper_back",
        head="head",
    )
    studies = [
        hand_path(
            swing, sites,
            stance_index=address,
            event_index=peak,
            event="Fastest observed club rotation",
            window_ms=(-350, 100),
        )
        for swing, address, peak in recordings
    ]
    page = hand_html(studies, note="Check the hand sites and the stance before comparing paths.")
    Path("hand-paths.html").write_text(page, encoding="utf-8")
```

Specify each index as a zero-based observation in its own recording. The caller identifies the event. A rotation peak can occur before or after contact. Check the same event definition and units in every source before comparing curves. The exported file contains all included site positions, labels, calibration details, notes and CSVs. Review it before sharing.

## Try a Comparison

1. Choose a pair. The slider uses the shared time interval in milliseconds from the event. Back and Next follow observations in A. The readouts show the actual time and index used in each recording.
2. Select **Front**, **Side**, **Top** or **Oblique**. Front faces the golfer. Side looks along the foot line from the golfer’s right. Top looks down with the golfer’s right on the right and the toes up the page, so a right-hander’s backswing runs clockwise. Drag a view or focus it and use the arrow keys to rotate both. The two small rings show the individual sites. The colored point marks their midpoint. The dotted connector ends at the waist. **Full view** adds foot, upper-body and head sites for context.
3. Compare the same instant with **Moving waist origin** on and off. Watch the trail change. Moving the origin removes waist translation while retaining the stance axes. It does not remove rotation.
4. Try the shorter trails during slow playback. The solid distance curve corresponds to A, the dashed curve to B. The distance uses the current waist and the midpoint of the two simultaneous sites. Select **Smooth playback** for interpolated positions between adjacent valid observations.
5. Print the current pair or download each native series. The CSV preserves full source windows even when the shared interval is shorter. Columns use metres, sample indices and elapsed milliseconds. Missing measurements leave blank fields.

## Interpret the Results

The stance origin is the midpoint of the two foot sites at the selected stance sample. X points from left to right foot projected onto the horizontal plane. Z follows the supplied up axis. Y is Z crossed with X and points toward the toes. The basis stays fixed throughout playback. Camera labels describe this constructed frame. Set up the stance with both feet planted. The report refuses a stance when an observed head does not stand above the feet, because the up axis is then wrong. It cannot detect swapped foot names, which turn every view around. Check that the hands start on the toe side in **Top**.

The native cursor uses the nearest observation within half the median interval. Ties go to the earlier sample. Smooth playback interpolates the position vectors before calculating distance. A missing site disables the quantities that require it. Intervals longer than 1.5 times the median spacing break the line and cannot be interpolated. Missing waist positions leave the fixed hand path available.

Wrist markers, hand sensors and the physical grip center can trace different paths. Body proportions, site placement and calibration affect these distances. The readout cannot establish a center of curvature, energy transfer or a preferred arc. [Hub-path kinematics](https://pubmed.ncbi.nlm.nih.gov/24149532/) and the [later model review](https://pubmed.ncbi.nlm.nih.gov/32955835/) give context on changing curvature and sensitivity to processing.
