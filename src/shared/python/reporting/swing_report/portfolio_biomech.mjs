/**
 * Biomechanics tabs for `portfolio.mjs` (#17826): swing planes, forces and
 * torques, and grip/stance sensitivity. Browser code only; `portfolio.py`
 * inlines this file into the offline page, so every helper name here must
 * stay unique across the joined script.
 *
 * Nothing is estimated here. A tab shows only channels the report package
 * actually carries (manifest metrics and sampled curves, matched by name)
 * and explains inline when a channel family is absent, so a missing tab
 * never reads as a zero.
 */

import {
  badge,
  el,
  isNumber,
  note,
  quantity,
  range,
  row,
  table,
  unitText,
  words,
} from './portfolio_parts.mjs';

const FORCE_TORQUE = /(^|_)(force|forces|torque|torques|wrench)(_|$)/;
const GRIP_STANCE = /(^|_)(grip|stance)(_|$)/;

/** A finite, non-boolean number from untrusted page data. */
const finiteNumber = (value) =>
  typeof value === "number" && Number.isFinite(value);

/** Manifest metrics of a swing report, or an empty map for other reports. */
function biomechMetrics(report) {
  const metrics = report?.manifest?.metrics;
  return metrics && typeof metrics === "object" && !Array.isArray(metrics)
    ? metrics
    : {};
}

/** Sampled curves of a swing report, or an empty map for other reports. */
function biomechCurves(report) {
  const series = report?.curves?.series;
  return series && typeof series === "object" && !Array.isArray(series)
    ? series
    : {};
}

function biomechSourceBadges(channel) {
  const icon = { measured: "●", fitted: "◆", simulated: "△" }[
    channel.provenance
  ];
  return [
    badge("source", icon, words(String(channel.provenance ?? "unspecified"))),
    isNumber(channel.residual) &&
      badge(
        "source",
        "ε",
        `Residual ${channel.residual.toPrecision(2)} ${unitText(channel.units)}`,
      ),
  ];
}

/** One metric table in the same shape as the other portfolio tabs. */
function biomechChannelTable(caption, metrics) {
  const rows = Object.entries(metrics).map(([key, channel]) => {
    if (!channel || typeof channel !== "object" || !("value" in channel)) {
      const detail =
        channel && typeof channel === "object" ? channel.detail : null;
      return el(
        "tr",
        { class: "sp-muted" },
        el("th", { scope: "row" }, words(key)),
        el(
          "td",
          { colspan: 3 },
          `Not available: ${detail ?? "No value was reported."}`,
        ),
      );
    }
    return row([
      words(key),
      quantity(channel.value, channel.units),
      Array.isArray(channel.bounds) && channel.bounds.length === 2
        ? range(channel.bounds, channel.units)
        : "—",
      biomechSourceBadges(channel),
    ]);
  });
  return table(caption, ["Metric", "Value", "Limits", "Source"], rows);
}

function biomechUnavailable(label, detail) {
  return el(
    "tr",
    { class: "sp-muted" },
    el("th", { scope: "row" }, label),
    el("td", { colspan: 2 }, `Not available: ${detail}`),
  );
}

/**
 * Plot every matching sampled curve, one plot per unit, on the shared swing
 * clock. Returns the plots (possibly empty when no timeline exists).
 */
function biomechPlots(context, test, title) {
  if (!context.time) return [];
  const byUnit = new Map();
  for (const [key, curve] of Object.entries(biomechCurves(context.report))) {
    if (!test(key) || !curve || typeof curve !== "object") continue;
    const units = curve.units;
    if (typeof units !== "string" || !units) continue;
    if (!byUnit.has(units)) byUnit.set(units, []);
    byUnit.get(units).push([key, words(key)]);
  }
  return [...byUnit.entries()].map(([units, channels]) =>
    context.time.plot(title, units, channels),
  );
}

function biomechChannelTab(context, test, caption, title, missing) {
  const metrics = Object.fromEntries(
    Object.entries(biomechMetrics(context.report)).filter(([key]) => test(key)),
  );
  const plots = biomechPlots(context, test, title);
  if (!Object.keys(metrics).length && !plots.length) return [note(missing)];
  return [
    ...plots,
    Object.keys(metrics).length ? biomechChannelTable(caption, metrics) : null,
  ];
}

export function forcesTorquesTab(context) {
  return biomechChannelTab(
    context,
    (key) => FORCE_TORQUE.test(key),
    "Forces and Torques",
    "Forces and Torques",
    "No force or torque channels in this report. The manifest records kinematics " +
      "and shaft deflection only; forces and torques are not estimated here, so " +
      "nothing is shown rather than a guessed value.",
  );
}

export function gripStanceSensitivityTab(context) {
  return biomechChannelTab(
    context,
    (key) => GRIP_STANCE.test(key),
    "Grip and Stance Sensitivity",
    "Grip and Stance Sensitivity",
    "No grip or stance sensitivity channels in this report. Sensitivity to grip " +
      "or stance changes would be a simulated what-if, and this report package " +
      "carries none, so nothing is estimated here.",
  );
}

/** A valid plane normal: three finite numbers with a non-zero length. */
function biomechNormal(plane) {
  const normal = plane?.normal;
  if (
    !Array.isArray(normal) ||
    normal.length !== 3 ||
    !normal.every(finiteNumber)
  )
    return null;
  if (Math.hypot(...normal) === 0) return null;
  return normal;
}

export function swingPlanesTab({ entry, report }) {
  const plane = report?.manifest?.conventions?.plane;
  const normal = biomechNormal(plane);
  const rows = [];

  if (normal) {
    const inclination = isNumber(entry?.plane_inclination_deg)
      ? entry.plane_inclination_deg
      : (Math.acos(Math.min(Math.abs(normal[2]) / Math.hypot(...normal), 1)) *
          180) /
        Math.PI;
    rows.push(
      row([
        "Plane Inclination",
        quantity(inclination, "deg"),
        "Angle between the functional swing plane and the ground.",
      ]),
      row([
        "Plane Normal",
        normal.map((value) => value.toPrecision(7)).join(", "),
        "Unit normal fitted to the clubhead path.",
      ]),
    );
  } else {
    rows.push(
      biomechUnavailable(
        "Plane Normal",
        "the report carries no valid three-component plane normal.",
      ),
      biomechUnavailable(
        "Plane Inclination",
        "it is derived from the plane normal, which is unavailable above.",
      ),
    );
  }

  const window = plane?.window_ms;
  if (
    Array.isArray(window) &&
    window.length === 2 &&
    window.every(finiteNumber) &&
    window[0] < window[1]
  ) {
    rows.push(
      row([
        "Plane Fit Window",
        range(window, "ms"),
        "Elapsed-time window the plane was fitted over.",
      ]),
    );
  } else {
    rows.push(
      biomechUnavailable(
        "Plane Fit Window",
        "the report carries no increasing fit window.",
      ),
    );
  }

  if (finiteNumber(plane?.rms_m) && plane.rms_m >= 0) {
    rows.push(
      row([
        "Plane Fit Residual",
        `${plane.rms_m.toPrecision(3)} m`,
        "Root-mean-square distance of fitted samples from the plane.",
      ]),
    );
  } else {
    rows.push(
      biomechUnavailable(
        "Plane Fit Residual",
        "the report carries no plane-fit RMS residual.",
      ),
    );
  }

  return [
    note(
      "The functional swing plane is fitted to the clubhead path over the window below.",
    ),
    table("Functional Swing Plane", ["Quantity", "Value", "Note"], rows),
  ];
}
