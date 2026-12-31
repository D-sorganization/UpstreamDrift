/** Intel POINT records for the existing SwingLab track loader (#17914, #18141).
 * Mirrors swinglab_parsers.parse_c3d_bytes. Validate interleaved analog samples and keep only point data.
 */
import { unitScaleToMeters } from '../rw3_viewer/core.mjs';

export const C3D_MAX_BYTES = 32 * 1024 * 1024;
function c3dRequire(ok, message) {
  if (!ok) throw new RangeError('C3D: ' + message);
}

function pointParameters(view, start, end) {
  const groups = new Map(), fields = [];
  function ascii(at, width) {
    let text = '';
    for (let i = at; i < at + width; i++) {
      const code = view.getUint8(i);
      c3dRequire(code >= 32 && code < 127, 'Invalid ASCII field.');
      text += String.fromCharCode(code);
    }
    return text.trim();
  }
  for (let offset = start + 4, count = 0; ; count++) {
    c3dRequire(count < 4096 && offset + 2 <= end, 'Invalid parameter list.');
    const length = Math.abs(view.getInt8(offset)), id = view.getInt8(offset + 1);
    if (!length || !id) break;
    const next = offset + 2 + length;
    c3dRequire(next + 2 <= end, 'Truncated parameter.');
    const key = ascii(offset + 2, length).toUpperCase(), step = view.getInt16(next, true);
    const limit = step ? next + step : end;
    c3dRequire(limit >= next + 2 && limit <= end, 'Invalid parameter offset.');
    if (id < 0) groups.set(-id, key);
    else {
      c3dRequire(next + 4 <= limit, 'Truncated type.');
      const type = view.getInt8(next + 2), rank = view.getUint8(next + 3), at = next + 4 + rank;
      c3dRequire([-1,1,2,4].includes(type) && at <= limit, 'Invalid type or dimensions.');
      const dims = Array.from({length:rank}, (_, i) => view.getUint8(next + 4 + i));
      const size = dims.reduce((a,b) => a*b, Math.abs(type));
      c3dRequire(at + size <= limit, 'Truncated field.');
      fields.push({id, key, type, at, dims, size});
    }
    if (!step) break;
    offset = limit;
  }
  const params = new Map(fields.map(p => [groups.get(p.id) + ':' + p.key, p]));
  function number(key, fallback, unsigned = false) {
    const p = params.get(key);
    if (!p && fallback != null) return fallback;
    c3dRequire(p && p.type > 0 && p.size >= p.type, 'Missing or invalid ' + key);
    if (p.type === 4) return view.getFloat32(p.at, true);
    if (p.type === 1) return view.getInt8(p.at);
    return unsigned ? view.getUint16(p.at,true) : view.getInt16(p.at,true);
  }
  function strings(key) {
    const p = params.get('POINT:' + key);
    c3dRequire(p?.type === -1 && p.dims.length <= 2 && p.size > 0, 'Missing or invalid POINT:' + key);
    const [width = 1, count = 1] = p.dims;
    return Array.from({length:count}, (_, i) => ascii(p.at + width * i, width));
  }
  return {number, strings, params};
}

/** Return the same named XYZ channels and native clock consumed by buildTrack. */
export function parseC3D(input) {
  const view = ArrayBuffer.isView(input)
    ? new DataView(input.buffer, input.byteOffset, input.byteLength) : new DataView(input);
  const size = view.byteLength;
  c3dRequire(size >= 512 && size <= C3D_MAX_BYTES && view.getUint8(1) === 80, 'Invalid header or size.');
  const start = (view.getUint8(0) - 1) * 512;
  c3dRequire(start >= 512 && start + 4 <= size, 'Truncated header.');
  c3dRequire(view.getUint8(start + 3) === 84, 'Only Intel processors are supported.');
  const end = start + view.getUint8(start + 2) * 512;
  c3dRequire(start < end && end <= size, 'Truncated parameters.');
  const {number, strings, params} = pointParameters(view, start, end);
  const sampleRate = number('POINT:RATE'), scale = number('POINT:SCALE');
  const units = strings('UNITS')[0].toLowerCase(), unitScaleMeters = unitScaleToMeters(units);
  c3dRequire(['m','cm','mm'].includes(units) && Number.isFinite(scale) && scale !== 0, 'Invalid units or scale.');
  c3dRequire(Number.isFinite(sampleRate) && sampleRate > 0, 'Invalid point rate.');
  const frames = number('POINT:FRAMES', null, true), points = number('POINT:USED');
  const analog = number('ANALOG:USED', 0), block = number('POINT:DATA_START', null, true);
  const bounded = (value, min, max) => Number.isInteger(value) && value >= min && value <= max;
  c3dRequire(bounded(frames,1,200000) && bounded(points,1,1024) && bounded(analog,0,128), 'Invalid frame layout.');
  c3dRequire(bounded(block,2,65535) && (block-1)*512 >= end, 'Data overlaps parameters.');
  const ratio = analog ? number('ANALOG:RATE') / sampleRate : 0, samples = Math.round(ratio);
  c3dRequire(!analog || (bounded(samples,1,C3D_MAX_BYTES) && Math.abs(ratio-samples) <= samples*1e-6), 'Invalid analog rate.');
  const width = scale < 0 ? 4 : 2, stride = width*(points*4 + samples*analog), data = (block-1)*512;
  c3dRequire(data + frames*stride <= size, 'Data section truncated.');
  const items = strings('LABELS').slice(0,points), itemMap = Object.create(null), columns = [], meta = {};
  c3dRequire(items.length === points && items.every(Boolean) && new Set(items).size === points, 'Missing or duplicate point labels.');
  if (params.has('POINT:X_SCREEN') && params.has('POINT:Y_SCREEN')) {
    meta.X_SCREEN = strings('X_SCREEN')[0]; meta.Y_SCREEN = strings('Y_SCREEN')[0];
  }
  const channels = ['X','Y','Z','Residual','CameraMask'];
  for (const item of items) {
    itemMap[item] = Object.create(null);
    for (const key of channels) itemMap[item][key] = columns.push(item + '|' + key) - 1;
  }
  const read = scale < 0 ? i => view.getFloat32(i,true) : i => view.getInt16(i,true);
  const rows = Array.from({length:frames}, (_, f) => {
    const row = new Float64Array(columns.length);
    for (let p=0; p<points; p++) {
      const pos = data + stride*f + width*4*p, base = p*channels.length, word = read(pos+3*width);
      c3dRequire(Number.isFinite(word) && word <= 65535, 'Invalid residual.');
      for (let k=0; k<3; k++) {
        const v = read(pos+k*width) * (scale < 0 ? 1 : scale);
        c3dRequire(word < 0 || Number.isFinite(v), 'Invalid position.');
        row[base+k] = word < 0 ? NaN : v;
      }
      // The Python parser uses np.rint, which rounds half-integer words to even.
      const packed = word % 2 === 0.5 ? Math.floor(word) : Math.round(word);
      row[base+3] = word < 0 ? -1 : (packed & 255) * Math.abs(scale);
      row[base+4] = word < 0 ? 0 : (packed >> 8) & 255;
    }
    if (width === 4) {
      const next = data + (f+1)*stride;
      for (let i=next-width*samples*analog; i<next; i+=width)
        c3dRequire(Number.isFinite(read(i)), 'Invalid analog sample.');
    }
    return row;
  });
  return {items, itemMap, rows, columns, meta, units, unitScaleMeters, sampleRate, playbackRate:sampleRate,
    declaredSamples:frames, declaredItems:points, declaredSubitems:channels.length, malformedRows:0, duplicateColumns:false};
}
