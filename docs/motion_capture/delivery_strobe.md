# Inspect Club Delivery

Generate a local report from optical captures in the shared Tour schema. Run from the repository root with the C3D reader installed.

```python
from pathlib import Path
from src.shared.python.motion_matching.delivery_strobe import delivery_html
from src.shared.python.motion_matching.tour_capture_contract import load_tour_capture
from src.shared.python.motion_matching.turn_receipt import capture_turn_inputs

trials = {
    name: capture_turn_inputs(load_tour_capture(Path(f"data/C3D_TA_{club}.c3d")))
    for name, club in [("Driver", "Driver"), ("7-iron", "Iron")]
}
Path("delivery.html").write_text(delivery_html(trials), encoding="utf-8")
```

Open the file in a browser. Try **Front**, which faces the golfer, near the estimated strike, then rotate to **End**, which looks along the ankle line from the golfer's right. **Top** looks down with the golfer's right on the right and the toes up the page. Turn on **Past only** to see how the grip and head arrive. Change the time window and strobe spacing for a denser view. The strobe counts samples in both directions from estimated impact. The slider also counts samples. The orange speed graph uses elapsed time with a dashed zero line.

The local page contains the supplied labels, time offsets and derived marker data for each entire recording. Use **Save still** to share just the current image. Check its label before sending.

## Read the Observations

- The origin is the midpoint of the outer ankle markers at address. Horizontal X runs left to right across the stance, Z points up and Y completes the right-handed frame toward the toes. Both toe markers must lie ahead of their ankles and the top of the head above them at address. Otherwise the report stops, because swapped foot labels or a wrong up axis would mirror every view. The view has no calibrated target line.
- Each endpoint is the centre of a three-marker group. If one site is missing, its entire group is unavailable at that instant. The other endpoint can remain visible. The white joining line and shaded ribbon help locate the clusters. They do not describe the true shaft geometry.
- Each speed is the 3D displacement magnitude from the previous observation divided by elapsed seconds. Speeds and paths break at gaps longer than three median sample intervals or missing endpoints. No smoothing is applied. Separation is the instantaneous 3D distance between the centres.
- The impact detector provides a timing estimate. Confirm the event independently before interpreting a sharp change. A single sample can materially change speed around contact. The display cannot identify a strike location or face angle.
