# Open Intact TRC Spans in Local Marker Review

Open **Motion Capture** and expand **Capture Controls** on smaller screens.
Choose **Review TRC Markers** and select a local tab-separated TRC v4 file.
This review path keeps the data in the browser. The existing motion pipeline
handles conversion, calibration and archival work.

## Verify the Data

1. Check the frame and marker counts, source unit, sample rate, extent and
   missing marker count. A single missing component makes a marker sample
   incomplete. Empty coordinates and NaN are missing. Zero is a measurement.
2. Verify the vertical axis from capture documentation. The XYZ header
   specifies component order. It cannot determine which direction is up.
3. Choose a complete span. Each option represents consecutive frames with
   every marker present. When there are more than 250 spans enter the
   one-based span number. The preview shows the original frame and time
   bounds before opening.
4. Select **Open 3D Review** or **Save Review JSON**. The viewer displays
   individual markers with no assumed anatomical links. Pause to inspect
   measured coordinates.

The first chosen frame becomes frame 1 at zero seconds. Positions are
converted to metres and time advances at DataRate. Keep the original TRC
and record the selected bounds separately. The JSON carries marker names
and positions and omits calibration, source path, prior frames and absolute
start time. Keep it in an authorized location.

## Scope

The reader checks the tab layout, XYZ triplets, unique names, consecutive
frame numbers, strictly increasing timestamps and agreement with the
declared sample clock. It accepts m, cm and mm and allows for the six-decimal
timestamp and rate rounding in the [pipeline writer](../../src/shared/python/motion_pipeline/sinks/trc_sink.py).
An empty cell after the last coordinate and blank lines at the end of the
file are ignored. It never interpolates across a gap or changes marker order.

The browser preview supports files up to 16 MiB, 100,000 rows, 512 markers,
256 characters per name, 300,000 points and 10,000 Hz. For a quick check,
use the [30-frame example](../../tests/data/motion_pipeline/golden/sample.trc)
or the [two-frame example](../../tests/data/motion_pipeline/pose2sim/sample_session/pose-3d/sample.trc).
