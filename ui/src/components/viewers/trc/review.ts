import { KINEMATICS_SCHEMA_VERSION, type KinematicsDocument, type Point } from "../kinematicsDocument";

const units = new Map([["m", 1], ["cm", 0.01], ["mm", 0.001]]);

function numberAt(text: string, label: string) {
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text) || !Number.isFinite(Number(text)))
    throw new TypeError("Invalid " + label);
  return Number(text);
}

function header(lines: string[]) {
  const fields = (index: number) => lines[index].split("\t").map((s) => s.trim());
  if (lines.length < 6 || fields(0).slice(0, 3).join(" ") !== "PathFileType 4 (X/Y/Z)")
    throw new TypeError("Expected tab-separated TRC v4 (X/Y/Z)");
  const keys = fields(1);
  const values = fields(2);
  if (keys.length !== values.length || new Set(keys).size !== keys.length)
    throw new TypeError("Ambiguous TRC metadata");
  const get = (key: string) => values[keys.indexOf(key)] ?? "";
  const rate = numberAt(get("DataRate"), "sample rate");
  const count = numberAt(get("NumFrames"), "frame count");
  const width = numberAt(get("NumMarkers"), "marker count");
  const unit = get("Units");
  const scale = units.get(unit);
  if (!scale) throw new TypeError("Expected m, cm or mm");
  if (rate <= 0 || rate > 10000 || !Number.isFinite(count * 1000 / rate))
    throw new RangeError("Unsupported sample rate");
  if (![count, width].every(Number.isSafeInteger) || count < 1 || width < 1 ||
      count > 100000 || width > 512 || count * width > 300000)
    throw new RangeError("Expected 1–100,000 frames, 1–512 markers and at most 300,000 points");
  const names = fields(3);
  if (names[0] !== "Frame#" || names[1] !== "Time")
    throw new TypeError("Expected Frame# and Time");
  const markers = Array.from({ length: width }, (_, i) => names[2 + i * 3]);
  if (markers.some((name) => !name || name.length > 256) || new Set(markers).size !== width ||
      names.slice(2).some((name, i) => name && (i % 3 !== 0 || i >= width * 3)))
    throw new TypeError("Expected one distinct name per marker");
  const axes = fields(4);
  const expected = markers.flatMap((_, i) => ["X", "Y", "Z"].map((axis) => axis + (i + 1)));
  if (axes[0] || axes[1] || expected.some((axis, i) => axes[i + 2] !== axis) ||
      axes.slice(2 + width * 3).some(Boolean))
    throw new TypeError("Invalid marker column order");
  return { rate, count, width, scale, unit, names: markers };
}

export function inspectTrc(text: string) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/, 100010);
  if (lines.length >= 100010) throw new RangeError("Too many rows");
  const meta = header(lines);
  const { rate, count, width, scale } = meta;
  const rows = lines.slice(5);
  if (!rows[0].trim()) rows.shift();
  while (rows.length && !rows[rows.length - 1].trim()) rows.pop();
  if (rows.length !== count) throw new RangeError("Frame count differs from the header");
  const times: number[] = [];
  const spans: { start: number; end: number }[] = [];
  let firstFrame = 0;
  let missing = 0;
  const frames = rows.map((line, i) => {
    const cells = line.split("\t").map((s) => s.trim());
    // Some exporters end every row in a tab. That adds an empty cell, not a coordinate.
    while (cells.length > 2 + 3 * width && !cells[cells.length - 1]) cells.pop();
    if (cells.length !== 2 + 3 * width) throw new TypeError("Wrong column count at row " + (i + 1));
    const frame = numberAt(cells[0], "frame index");
    if (!i) firstFrame = frame;
    if (!Number.isSafeInteger(frame) || frame !== firstFrame + i)
      throw new RangeError("Expected consecutive frame numbers");
    const time = numberAt(cells[1], "timestamp");
    // The repository TRC writer rounds timestamps and rates to six decimal places.
    const tolerance = Math.min(0.01 / rate, 1.01e-6 + i * 5.1e-7 / (rate * rate));
    if (i && (time <= times[i - 1] || Math.abs(time - times[0] - i / rate) > tolerance))
      throw new RangeError("Timestamp disagrees with DataRate at frame " + frame);
    times.push(time);
    const points: Point[] = [];
    for (let j = 0; j < width; j++) {
      const xyz = cells.slice(2 + j * 3, 5 + j * 3).map((s) =>
        !s || /^nan$/i.test(s) ? null : numberAt(s, "coordinate at frame " + frame) * scale);
      if (xyz.includes(null)) missing++;
      else points.push(xyz as Point);
    }
    if (points.length !== width) return null;
    const last = spans[spans.length - 1];
    if (last && last.end === i - 1) last.end = i;
    else spans.push({ start: i, end: i });
    return points;
  });
  return { ...meta, firstFrame, frames, times, spans, missing };
}

export type TrcReview = ReturnType<typeof inspectTrc>;

export function reviewClip(source: TrcReview, index: number, up: "y" | "z"): KinematicsDocument {
  const span = source.spans[index];
  if (!span || (up !== "z" && up !== "y")) throw new RangeError("Select a complete span and up axis");
  const frames = source.frames.slice(span.start, span.end + 1).map((points) => {
    if (!points) throw new RangeError("Incomplete frame");
    return points;
  });
  return {
    schema_version: KINEMATICS_SCHEMA_VERSION,
    frame_rate_hz: source.rate, up_axis: up, frames,
    joints: source.names.map((name) => ({ name, parent: null })),
  };
}
