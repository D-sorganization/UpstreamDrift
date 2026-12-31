# Coaching Layouts

Open the **Biomechanics** tab in the analysis panel. Load a recording or import a trajectory or result. Select the channels and colors for a lesson.

## Keep Scales Comparable

The common Y limits affect every selected unit by default. Open **Coaching layout** and enable a separate scale to give a unit its own bounds. Leaving both fields blank lets that plot choose its own limits independently. For instance, use the common limits for two angle traces and a separate scale for the distance from wrist to waist. **Reset scales** returns every plot to automatic limits.

The missing count is the number of unavailable values. The clipped count is the number of available samples outside the requested bounds. Values equal to a bound are visible. The CSV and result JSON retain all their values. Tick labels are rounded for readability. A limit on one side fixes that edge and uses the available data for the other edge. If the entire trace is outside the interval, the chart shows an empty window.

## Reuse a Layout

Select **Save layout** to download a small JSON file that holds the visible channel keys, definitions, frames, units, colors, range choices, event visibility and coordinate conventions. The layout excludes observations, source names, calibration IDs and event times. Review any custom channel names or descriptions before sharing it.

Load another trial and select **Load layout** with the same display units. Applying a layout requires matching channel metadata, world frame and coordinate convention. A rejected file leaves the plots unchanged. Review calibration, sensor placement and equipment separately. Matching display settings do not establish equivalent measurements.

Loading a new recording resets the plotted ranges. A successful change of angle units clears common limits and removes overrides for units no longer present. Save the layout first to restore those choices later.
