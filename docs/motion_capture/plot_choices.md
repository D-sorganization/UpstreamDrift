# Reuse a Swing Report Selection

In the desktop Swing Report dialog, choose **Custom Selection**, tick the
plots to revisit and click **Save Plot Choices**. Full Report also works
when every enabled plot has a portable ID. Choose a new filename. A local
file can be reused across players. Keep player details out of the filename.

In another report, click **Review Plot Choices**. Check the available
and unavailable lists. **Apply** switches to Custom and replaces the
selection with the available plots in the receiving report's order.
Cancel keeps the previous mode and checkboxes. If nothing matches,
no change is possible. Export remains a separate action.

## File Contract

A version 1 file is one UTF-8 JSON object up to 4096 bytes. For example,

```json
{"schema":"upstreamdrift.plot-choices.v1","plots":["clubhead_speed_ts","clubhead_path"]}
```

The two fields are required. The list must contain at least one distinct
registry plot ID. Duplicate entries, unknown IDs, repeated object keys
and extra fields are rejected. The file stores no readings, labels,
identities, export directories, engine names or free text.

Both native builder and registry IDs map to the same portable key when
the quantity and plot kind match. The v1 full example's clubhead path
scatter and the registry's path time series both select clubhead position.
The receiving report controls the rendering, units and uncertainty.
Always check those before comparing results. Withheld, absent, disabled
or ambiguous plots are unavailable. An unsupported selection cannot be
saved in part.

## Use the Same File on the Web

The web Swing Report dialog offers the same **Save Plot Choices** and
**Review Plot Choices** actions when the view service supplies the optional
`plot_choice_keys` map. The web client reads the file locally. Applying
a choice changes the checkboxes only. Submit the report for validation
and request package downloads separately.

`ReportViewModel` provides the matching rules for both clients. The
web catalog contains only registry keys and their English display names.
The API parity test checks it against `PLOT_REGISTRY`.
