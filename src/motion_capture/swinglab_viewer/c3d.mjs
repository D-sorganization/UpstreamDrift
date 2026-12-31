/** Offline point adapter for the Intel C3D subset in swinglab_parsers.py (#17937). */
import { parseRW3, unitScaleToMeters } from '../rw3_viewer/core.mjs';

const C3D_LIMIT = 32 * 1024 * 1024;
function checkC3D(ok, field) {
  if (!ok) throw new RangeError('Invalid C3D ' + field);
}

/** Parameter links are relative to the offset word, and groups may follow their records. */
function pointParameters(view, start, end) {
  const groups = new Map(), records = [];
  function ascii(at, size) {
    const bytes = new Uint8Array(view.buffer, at, size);
    checkC3D(bytes.every(b => b >= 32 && b <= 126), 'text');
    return String.fromCharCode(...bytes).trim();
  }
  for (let pos = start + 4, steps = 0; ; steps++) {
    checkC3D(steps < 4096 && pos + 2 <= end, 'parameter list');
    const length = Math.abs(view.getInt8(pos)), group = view.getInt8(pos + 1);
    if (!length || !group) break;
    const link = pos + 2 + length;
    checkC3D(link + 2 <= end, 'parameter name');
    const name = ascii(pos + 2, length).toUpperCase(), step = view.getInt16(link, true);
    const next = step ? link + step : end;
    checkC3D(next >= link + 2 && next <= end, 'parameter offset');
    if (group < 0) groups.set(-group, name);
    else {
      checkC3D(link + 4 <= next, 'parameter record');
      const type = view.getInt8(link + 2), n = view.getUint8(link + 3), at = link + 4 + n;
      checkC3D([-1, 1, 2, 4].includes(type) && at <= next, 'parameter dimensions');
      const dims = new Uint8Array(view.buffer, link + 4, n);
      const size = dims.reduce((a, b) => a * b, Math.abs(type));
      checkC3D(at + size <= next, 'parameter payload');
      records.push({ group, name, at, type, dims, size });
    }
    if (!step) break;
    pos = next;
  }
  const params = new Map(records.map(r => [groups.get(r.group) + ':' + r.name, r]));
  function number(key, fallback) {
    const r = params.get(key);
    if (!r && fallback !== undefined) return fallback;
    checkC3D(r && r.type > 0 && r.size === r.type, key);
    if (r.type === 1) return view.getInt8(r.at);
    if (r.type === 4) return view.getFloat32(r.at, true);
    return ['POINT:FRAMES', 'POINT:DATA_START'].includes(key) ? view.getUint16(r.at, true) : view.getInt16(r.at, true);
  }
  function strings(key) {
    const r = params.get(key);
    checkC3D(r?.type === -1 && r.dims.length <= 2 && r.size > 0, key);
    const [width = 1, count = 1] = r.dims;
    return Array.from({ length: count }, (_, i) => ascii(r.at + i * width, width));
  }
  const meta = {};
  for (const key of ['X_SCREEN', 'Y_SCREEN']) if (params.has('POINT:' + key)) meta[key] = strings('POINT:' + key)[0];
  return { number, strings, meta };
}

/** Return native-unit point rows compatible with buildTrack. Gaps never become measured zeroes. */
export function parseC3D(buffer) {
  if (!(buffer instanceof ArrayBuffer)) throw new TypeError('Expected C3D bytes.');
  const view = new DataView(buffer), length = view.byteLength;
  checkC3D(length >= 512 && length <= C3D_LIMIT && view.getUint8(1) === 80, 'header');
  const start = (view.getUint8(0) - 1) * 512;
  checkC3D(start >= 512 && start + 4 <= length && view.getUint8(start + 3) === 84, 'processor (Intel required)');
  const end = start + view.getUint8(start + 2) * 512;
  checkC3D(end > start && end <= length, 'parameter section');
  const { number, strings, meta } = pointParameters(view, start, end);
  const integer = (key, min, max, fallback) => {
    const value = number(key, fallback);
    checkC3D(Number.isInteger(value) && value >= min && value <= max, key);
    return value;
  };
  const offset = (integer('POINT:DATA_START', 2, 65535) - 1) * 512;
  const frames = integer('POINT:FRAMES', 1, 200000), count = integer('POINT:USED', 1, 1024);
  const scale = number('POINT:SCALE'), sampleRate = number('POINT:RATE');
  const units = strings('POINT:UNITS')[0].toLowerCase();
  checkC3D(['mm', 'cm', 'm'].includes(units), 'units');
  checkC3D(Number.isFinite(scale) && scale !== 0 && Number.isFinite(sampleRate) && sampleRate > 0, 'clock or scale');
  const analog = integer('ANALOG:USED', 0, 128, 0);
  const ratio = analog ? number('ANALOG:RATE') / sampleRate : 0, samples = Math.round(ratio);
  checkC3D(!analog || (samples > 0 && Math.abs(ratio - samples) <= 1e-6 * samples), 'analog clock');
  const floating = scale < 0, width = floating ? 4 : 2, stride = (4 * count + analog * samples) * width;
  checkC3D(offset >= end && offset + frames * stride <= length, 'data (overlapping or truncated)');
  const items = strings('POINT:LABELS').slice(0, count);
  checkC3D(items.length === count && items.every(Boolean) && new Set(items).size === count, 'point labels');
  const columns = [], itemMap = Object.create(null);
  for (const item of items) {
    const map = itemMap[item] = Object.create(null);
    for (const key of ['X', 'Y', 'Z', 'Residual']) map[key] = columns.push(item + '|' + key) - 1;
  }
  const read = at => floating ? view.getFloat32(at, true) : view.getInt16(at, true);
  let measured = false;
  const rows = Array.from({ length: frames }, (_, frame) => {
    const row = new Float64Array(count * 4), base = offset + frame * stride;
    for (let i = 0; i < row.length; i += 4) {
      const fourth = read(base + (i + 3) * width);
      checkC3D(Number.isFinite(fourth) && fourth <= 65535, 'residual');
      if (fourth < 0) { row.fill(NaN, i, i + 3); row[i + 3] = -1; continue; }
      measured = true;
      for (let j = i; j < i + 3; j++) {
        row[j] = read(base + j * width) * (floating ? 1 : scale);
        checkC3D(Number.isFinite(Math.fround(row[j])), 'point');
      }
      row[i + 3] = (Math.round(fourth) & 255) * Math.abs(scale);
    }
    return row;
  });
  checkC3D(measured, 'capture (no measured points)');
  return { format: 'c3d', items, itemMap, columns, rows, meta, units, unitScaleMeters: unitScaleToMeters(units),
    sampleRate, playbackRate: sampleRate, sampleRateAssumed: false, declaredSamples: frames, declaredItems: count,
    declaredSubitems: 4, malformedRows: 0, duplicateColumns: false };
}

/** Select the binary reader before decoding text, for either local file picker or a drop. */
export async function readSwing(file) {
  if (!/\.c3d$/i.test(file.name)) return parseRW3(await file.text(), file.name);
  checkC3D(file.size <= C3D_LIMIT, 'file size (32 MiB maximum)');
  return parseC3D(await file.arrayBuffer());
}
