# Private Phase-Work Renderer

This tool (#18157) animates the two planar phases produced by
[`signed_phase_work.export_phase`](signed_phase_work.md). It accepts a
synthetic fixture only. Keep the input, video, plot, numeric sidecars,
stills and any transcripts outside the repository, review threads,
releases and public storage. Source rights and owner approval are
unresolved. This command does not grant permission to publish.

## Input

Use a JSON object with exactly four fields. Supply `schema` equal to
`drift-phases-v1`, `source` equal to `synthetic`, `impact_s` in seconds and
`phases` containing two complete exports in order. The first phase starts
at the supplied top mark and ends at the lead-arm-horizontal mark. The
second begins at that same sample time and stops 0.020 seconds before
impact. The input producer identifies the events. The renderer checks
their order and cutoff and does not infer the events from the power data.

The accounting checks use relative tolerances only. Work residuals are
bounded by $10^{-9}\int (|P_{force}|+|P_{couple}|)\,dt$ over the phase for the
same component. Total work uses the sum of the drift and control bounds
because those parts can cancel. Power residuals use $10^{-9}$ of the peak
$|P_d|+|P_c|$. An interface with zero power must therefore report exactly
zero work. Drift couple power must be exactly zero. The shared boundary and
the cutoff agree within $10^{-12}$ of the largest clock reading.

Obtain the SHA-256 digest of the exact UTF-8 input bytes from the producer.
Pass that pin separately. A pin establishes identity, not data rights.
Using the development environment with ImageIO, FFmpeg, Pillow and the
Matplotlib fonts, run the following in the checkout.

```sh
export PYTHONPATH=".:vendor/ud-tools/src"
python3 -m scripts.research.render_drift_transfer "$PHASES" --sha256 "$PIN" --out "$PRIVATE_RUN"
```

Use an external input file and a fresh external destination. The command
checks resolved paths and refuses Git worktrees. An encoder failure
leaves no partial output directory. A successful run creates a private
directory with the following files.

| File               | Interpretation                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------- |
| `work.mp4`         | 24 fps. Each phase takes three seconds plus a one-second hold at its final sample.       |
| `work.png`         | Both uncompressed end frames, first phase above second.                                  |
| `plot_values.json` | Exact unrounded plotted end values in phase order, including withheld shares as null.    |
| `manifest.json`    | Input digest, output hashes, display conventions, source time and index for every frame. |

## Reading the Display

Each line starts at zero joules at its own phase boundary. Each row has
a fixed symmetric work scale for that phase. Positive work goes into the
distal segment. A frame uses the last achieved sample at or before the
display clock. The three traces are signed drift, control and total work.
The table gives the signed cumulative joules plus instantaneous force and
couple powers separately in watts. Display numbers are rounded. The
sidecar retains the original exported numbers.

Drift uses zero command at the same achieved state. Control is the
residual. The two grips form one hand-to-club boundary and the rigid
shaft stores no spring energy. The split is separate from a forward
zero-torque trajectory and from induced power. Earlier muscle work and
gravity shaped the motion. The quantities can have opposite signs.

Percentages appear only on the phase-end frames beside the joules.
For each interface and phase the exporter withholds both shares at
zero net work or when
$|W_d+W_c| < 0.2\int (|P_d|+|P_c|)\,dt$.
The 0.2 convention is fixed before rendering. The display never clamps
negative shares or values above 100 percent.

Run `python3 -m pytest --timeout=60 tests/research/test_drift_phase_inputs.py tests/research/test_render_drift_transfer.py tests/research/test_signed_phase_work.py` to check the pipeline.
