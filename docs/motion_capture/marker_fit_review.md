# Reviewing Marker Fit in Matched Swings

Open **Matched Swings** and select a candidate with stored model and target
positions. The original 3D preview remains available for model-only runs.
When a target is present, **3D Fit Error** appears below the preview.

## Reviewing a Frame

1. Scrub the frame slider. The heading identifies the frame currently
   shown, starting at one. A loading message identifies a pending request.
   If loading fails, the last displayed frame retains its own number.
2. Check **Paired**. The denominator counts model markers. A pair requires
   exactly one marker of the same name on each side, a valid target and
   finite XYZ coordinates. A marker lost in the recording counts as
   unpaired even when the file marks it valid. Missing targets can change
   the set of markers between frames.
3. Select **XY**, **XZ** or **YZ** to inspect two axes. A circle represents
   the target and a square the model. The dashed ring follows the focus
   marker. Each plane uses equal horizontal and vertical scale. Check the
   scale bar because the view fits each frame independently.
4. **Follow Largest** tracks the greatest 3D distance in the current frame.
   Choose a particular marker to keep it in focus while scrubbing. If it
   drops out, the component readout becomes unavailable until it returns.
5. Inspect **Model − Target** for the signed coordinate differences in
   millimetres. Check the candidate's coordinate convention before giving
   those differences an anatomical interpretation.

## Reading the Numbers

For a paired marker, the distance is the Euclidean norm of the three
model-minus-target coordinates. The frame RMS is the square root of the
mean squared distance over all paired markers in that frame. Calculations
use metres and convert to millimetres only for display. The sorted bars
share the largest distance in the current frame as their full width.

A model displaced 3 mm in X and 4 mm in Y has a 5 mm distance even in
a projection where one of those axes is hidden. A second marker with a
12 mm distance gives an RMS of 9.19 mm. Masking that second marker would
bring RMS down to 5 mm without improving the first marker's fit.
When no valid pair remains, the preview API returns `null` for
`rms_error_m`. A measured zero requires at least one valid pair.

These values describe reconstruction error. They do not quantify swing
quality, physical feasibility or deviation from a professional golfer.
The run-level verdict and acceptance checks remain separate.

## Verification

Run `npm run test:run -- CandidateReview MatchedSwings candidatePreview markerFit`
from `ui`. The tests cover the relative browser URL, the absolute desktop
URL, invalid coordinates, missing markers, out-of-order requests, run
identity, retries, projections and selection across frames.
