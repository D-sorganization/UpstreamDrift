/** Segmented joint traces, frame status and hover diagnostics (#17960).
 *
 * A trace is a list of runs of consecutive measured frames. Nothing here joins
 * two runs, so a drawn edge can never cross a dropout.
 */

/** Ordered by severity: a larger value is worse. */
export const FRAME_STATUS = Object.freeze({ TRACKED: 0, INTERPOLATED: 1, SHORT_GAP: 2, DROPOUT: 3 });
export const STATUS_LABELS = Object.freeze(['tracked', 'interpolated, not measured', 'short gap, no measurement', 'dropout, no measurement']);
/** Interior gaps up to this length may be interpolated; they are never drawn as measured. */
export const MAX_SHORT_GAP_FRAMES = 5;

/** Runs of equal value: [{ start, end, value }], both ends inclusive. */
export function runsOf(values) {
  const runs = [];
  for (let i = 0; i < values.length; i++) {
    const current = runs[runs.length - 1];
    if (current && current.value === values[i]) current.end = i;
    else runs.push({ start: i, end: i, value: values[i] });
  }
  return runs;
}

/** Gaps of a per-frame status array, in time order. */
export const gapsOf = (status) => runsOf(status)
  .filter((run) => run.value !== FRAME_STATUS.TRACKED)
  .map(({ start, end, value }) => ({ start, end, status: value }));

/** Per-frame status of a validity array, before any interpolation. */
export function statusOf(valid) {
  const status = new Uint8Array(valid.length);
  for (const { start, end, value } of runsOf(valid)) {
    if (value) continue;
    const interior = start > 0 && end < valid.length - 1;
    status.fill(interior && end - start < MAX_SHORT_GAP_FRAMES ? FRAME_STATUS.SHORT_GAP : FRAME_STATUS.DROPOUT, start, end + 1);
  }
  return status;
}

/** Positions in metres, validity, status, drawable segments and gaps of one item. */
export function buildTrack(parsed, item) {
  const map = parsed.itemMap[item];
  if (!map || !['X', 'Y', 'Z'].every((axis) => axis in map)) throw new Error(`Item '${item}' lacks X, Y, Z channels.`);
  const scale = parsed.unitScaleMeters;
  if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`Unrecognized or missing units '${parsed.units}'; cannot place '${item}' in metres.`);
  const n = parsed.rows.length, positions = new Float32Array(3 * n), valid = new Uint8Array(n);
  parsed.rows.forEach((row, f) => {
    const x = row[map.X], y = row[map.Y], z = row[map.Z];
    if (!(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z))) return;
    valid[f] = 1;
    positions[3 * f] = x * scale; positions[3 * f + 1] = y * scale; positions[3 * f + 2] = z * scale;
  });
  const status = statusOf(valid), segments = runsOf(valid).filter((run) => run.value).map(({ start, end }) => ({ start, end }));
  return { item, frames: n, positions, valid, status, segments, gaps: gapsOf(status) };
}

/** Clip a segment to playback frames [from, to]; writes { start, count } without allocating. */
export function clipSegment(segment, from, to, out) {
  const start = Math.max(segment.start, from), end = Math.min(segment.end, to);
  out.start = start;
  out.count = Math.max(0, end - start + 1);
  return out;
}

/** Per-frame worst status over tracks of equal length. */
export function worstStatus(tracks) {
  if (tracks.length === 0) throw new RangeError('At least one track is required.');
  const worst = Uint8Array.from(tracks[0].status);
  for (const track of tracks) {
    if (track.frames !== worst.length) throw new RangeError('Tracks must have the same number of frames.');
    for (let f = 0; f < worst.length; f++) if (track.status[f] > worst[f]) worst[f] = track.status[f];
  }
  return worst;
}

/** Reduce frames to `width` columns, keeping the worst frame of each so short gaps stay visible. */
export function railColumns(status, width) {
  if (!Number.isInteger(width) || width < 1) throw new RangeError('Rail width must be a positive integer.');
  const columns = new Uint8Array(width), n = status.length;
  for (let c = 0; c < width; c++) {
    const first = Math.floor((c * n) / width), end = Math.max(first + 1, Math.floor(((c + 1) * n) / width));
    for (let f = first; f < end && f < n; f++) if (status[f] > columns[c]) columns[c] = status[f];
  }
  return columns;
}

/** First gap starting after `frame`, wrapping to the first gap; null when there is none. */
export const nextGap = (gaps, frame) => gaps.find((gap) => gap.start > frame) ?? gaps[0] ?? null;

/** Plain-text diagnosis of one frame; the caller must render it with textContent. */
export function describeFrame(track, frame, sampleRate) {
  if (!Number.isInteger(frame) || frame < 0 || frame >= track.frames) throw new RangeError(`Frame ${frame} is outside 0–${track.frames - 1}.`);
  const time = Number.isFinite(sampleRate) && sampleRate > 0 ? `${(frame / sampleRate).toFixed(4)} s` : 'no clock';
  const parts = [track.item, `frame ${frame}`, time, STATUS_LABELS[track.status[frame]]];
  if (track.status[frame] <= FRAME_STATUS.INTERPOLATED) {
    const coords = track.sourcePositions ?? track.positions;
    parts.push(`${Array.from(coords.subarray(3 * frame, 3 * frame + 3), (v) => v.toFixed(3)).join(', ')} m`);
  }
  if (track.valid[frame]) {
    parts.push(`trace ${track.segments.findIndex((segment) => frame <= segment.end) + 1} of ${track.segments.length}`);
  } else {
    const gap = track.gaps.find(({ end }) => frame <= end), reason = track.reasonLabels?.[track.reasons[frame]];
    parts.push(`frames ${gap.start}–${gap.end} (${gap.end - gap.start + 1})`);
    if (reason) parts.push(`not filled: ${reason}`);
    if (track.status[frame] === FRAME_STATUS.INTERPOLATED) parts.push(`confidence ${track.confidence[frame].toFixed(2)}`);
  }
  return parts.join(' · ');
}

/** Nearest measured or interpolated sample on screen. `project(x, y, z, out)` writes pixels and returns visibility. */
export function pickSample(tracks, project, { x, y, radius, from, to }) {
  const pixel = { x: 0, y: 0 };
  if (!(Number.isFinite(radius) && radius >= 0)) throw new RangeError('The pick radius must be a finite number, not negative.');
  let best = null, nearest = radius * radius;
  for (const track of tracks) {
    for (let f = Math.max(0, from); f <= Math.min(to, track.frames - 1); f++) {
      if (track.status[f] > FRAME_STATUS.INTERPOLATED) continue;
      const p = 3 * f;
      if (!project(track.positions[p], track.positions[p + 1], track.positions[p + 2], pixel)) continue;
      const distance = (pixel.x - x) ** 2 + (pixel.y - y) ** 2;
      if (distance <= nearest) { nearest = distance; best = { track, frame: f }; }
    }
  }
  return best;
}
