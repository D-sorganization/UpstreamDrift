# Swing Lesson PDF

Use this option to give a player a single graphic to discuss and space to
write a practice cue. A normal swing report package includes source data.
Even a Custom package can contain CSV files for plots you left unchecked.

## Choose the Pages

In the desktop **Swing Report** dialog, choose **Custom Selection**, check
the plots you want and click **Save Plot-Only PDF**. Choose a new filename
ending in `.pdf`. Full mode prints every enabled row shown in the dialog.
If any choice is unsupported, select only the supported rows and try again.

For a local example, run this from the repository root with the synthetic
fixture. Repeat `--plot` for another page. Pages follow the report order.

```bash
python -m src.shared.python.reporting.swing_report handout \
  --report tests/fixtures/swing_report/valid_full.json \
  --plot clubhead_speed_ts --plot clubhead_path --out lesson.pdf
```

The file contains the selected graphics with units, engine names, supplied
bounds and a blank practice area. It omits the report document, capture
and run IDs, free-form source labels, attachments and other data series.
Plotted measurements remain sensitive. Check the complete PDF and obtain
permission before sharing it. Use the existing package for reproducibility.

## Read the Graphic

- The common horizontal scale is simulation time in seconds. Zero has no
  implied relationship to impact. The engine traces describe simulations.
- Compare clubhead speed in m/s or one world position component in metres.
  The fixture's Clubhead Path records X only. Dots show this component over
  time. A single component cannot establish a spatial path.
- A gap represents a missing sample. The lower chart has its own vertical
  scale. It shows the provisional engine spread supplied by the report.
  These bounds do not define a coaching target or a confidence interval.
- Both fixture pages deliberately exercise the warning for values outside
  the supplied bounds. Check the generating model before drawing conclusions.

The current handout supports up to six distinct engines on matching sample
clocks in the Z-up world frame. Choose the same axis across engines. Empty
series, unavailable quantities, incompatible clocks and sequence timelines
cannot produce a handout. Existing report and package exports are unchanged.
