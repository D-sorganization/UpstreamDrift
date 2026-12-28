/**
 * Zero-dependency offline RW3 viewer core engine (#17836, Refs #17412, #17564).
 * Pure ES module with Design by Contract preconditions and postconditions.
 */
export const SKELETON_PAIRS = Object.freeze([
  ['Pelvis', 'UprBody', '#94a3b8'], ['UprBody', 'Head', '#94a3b8'],
  ['UprBody', 'RUprArm', '#38bdf8'], ['RUprArm', 'RHand', '#38bdf8'],
  ['UprBody', 'LUprArm', '#22c55e'], ['LUprArm', 'LHand', '#22c55e'],
  ['Pelvis', 'RShin', '#38bdf8'], ['RShin', 'RFoot', '#38bdf8'],
  ['Pelvis', 'LShin', '#22c55e'], ['LShin', 'LFoot', '#22c55e'],
  ['LHand', 'Club', '#f59e0b'], ['RHand', 'Club', '#fbbf24'],
]);

const isSectionHeader = (raw) => {
  const s = raw.trim();
  return s.startsWith('[') && s.endsWith(']') && !raw.includes('\t');
};
const lookupMeta = (meta, name) => {
  const key = Object.keys(meta).find((k) => k.toLowerCase() === name.toLowerCase());
  return key === undefined ? null : meta[key];
};
const lookupMetaNum = (meta, name) => {
  const raw = lookupMeta(meta, name);
  const n = raw === null ? Number.NaN : Number.parseFloat(raw);
  return Number.isFinite(n) ? n : null;
};

/** Parse a sectioned AMM `.rw3` payload without silently dropping rows. */
export function parseRW3(text, fileName = 'capture.rw3') {
  if (typeof text !== 'string' || text.trim().length === 0) {
    throw new TypeError('RW3 input must be a non-empty string.');
  }
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/);
  const meta = {}, extraSections = {};
  let dataIdx = -1, currentKey = null;
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i], trimmed = raw.trim();
    if (isSectionHeader(raw)) {
      const key = trimmed.slice(1, -1).trim();
      if (key.toLowerCase() === 'data') { dataIdx = i; break; }
      currentKey = key;
      extraSections[currentKey] ??= [];
    } else if (currentKey !== null && trimmed !== '') {
      extraSections[currentKey].push(raw);
      if (!(currentKey in meta)) meta[currentKey] = trimmed;
    }
  }
  if (dataIdx === -1 || dataIdx + 1 >= lines.length) {
    throw new Error('Could not find a [Data] section with a header row.');
  }
  const rawHeader = lines[dataIdx + 1].split('\t');
  while (rawHeader.length > 0 && rawHeader[rawHeader.length - 1].trim() === '') rawHeader.pop();
  const columns = rawHeader.map((col, idx) => col.trim() || `Col_${idx}`);
  const colCount = columns.length;
  if (colCount === 0) throw new Error('The [Data] header row contains no columns.');

  const rows = [];
  let malformedRows = 0;
  for (let i = dataIdx + 2; i < lines.length; i++) {
    const line = lines[i];
    if (!line || !line.trim()) continue;
    if (isSectionHeader(line)) break;
    const parts = line.split('\t');
    while (parts.length > colCount && parts[parts.length - 1].trim() === '') parts.pop();
    const row = new Float64Array(colCount);
    let bad = parts.length !== colCount;
    for (let c = 0; c < colCount; c++) {
      const cell = c < parts.length ? parts[c].trim() : '';
      const val = cell === '' ? Number.NaN : Number(cell);
      if (!Number.isFinite(val)) bad = true;
      row[c] = Number.isFinite(val) ? val : Number.NaN;
    }
    if (bad) malformedRows++;
    rows.push(row);
  }
  if (rows.length === 0) throw new Error('No numeric data rows found under [Data].');

  const items = [], itemMap = {};
  columns.forEach((col, idx) => {
    const sep = col.indexOf('|');
    const item = sep >= 0 ? col.slice(0, sep).trim() : 'General';
    const sub = sep >= 0 ? col.slice(sep + 1).trim() : col;
    if (!itemMap[item]) { items.push(item); itemMap[item] = {}; }
    itemMap[item][sub] = idx;
  });
  const parsedRate = lookupMetaNum(meta, 'Sample Rate');
  return {
    fileName: String(fileName || 'capture.rw3'),
    meta, extraSections, columns, items, itemMap, rows,
    sampleRate: parsedRate !== null && parsedRate > 0 ? parsedRate : 240,
    units: lookupMeta(meta, 'Units') || 'cms',
    declaredSamples: lookupMetaNum(meta, 'Samples'),
    declaredItems: lookupMetaNum(meta, 'Items'),
    declaredSubitems: lookupMetaNum(meta, 'Subitems'),
    malformedRows,
  };
}

/** Return a zero-PII structural integrity summary for a parsed capture. */
export function computeIntegrity(parsed) {
  const observedRows = parsed.rows.length, declaredSamples = parsed.declaredSamples;
  const sampleDelta = declaredSamples !== null ? observedRows - declaredSamples : null;
  const observedCols = parsed.columns.length;
  const expectedCols = parsed.declaredItems !== null && parsed.declaredSubitems !== null
    ? parsed.declaredItems * parsed.declaredSubitems : null;
  const colDelta = expectedCols !== null ? observedCols - expectedCols : null;
  const malformedRows = parsed.malformedRows;
  const ok = (sampleDelta === null || sampleDelta === 0) && (colDelta === null || colDelta === 0) && malformedRows === 0;
  return { observedRows, declaredSamples, sampleDelta, observedCols, expectedCols, colDelta, malformedRows, ok };
}
/** Compute local Z = X x Y direction cosine vector (right-handed). */
export function directionCosineZ(xx, xy, xz, yx, yy, yz) {
  if (![xx, xy, xz, yx, yy, yz].every((v) => typeof v === 'number' && Number.isFinite(v))) {
    throw new RangeError('Direction cosine components must be finite numbers.');
  }
  return [xy * yz - xz * yy, xz * yx - xx * yz, xx * yy - xy * yx];
}
export function unitScaleToMeters(units) {
  const lower = String(units || '').trim().toLowerCase();
  return lower.startsWith('cm') ? 0.01 : lower.startsWith('mm') ? 0.001 : 1.0;
}
/** Central-difference 3D speed in m/s for an item with X, Y, Z subitems. */
export function computeSpeedSeries(parsed, item) {
  const m = parsed.itemMap[item];
  if (!m || !('X' in m && 'Y' in m && 'Z' in m)) throw new Error(`Item '${item}' lacks X, Y, Z channels.`);
  const n = parsed.rows.length, values = new Float64Array(n);
  const dt = 1 / parsed.sampleRate, scale = unitScaleToMeters(parsed.units);
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(n - 1, i + 1), span = (i1 - i0) * dt;
    if (span <= 0) { values[i] = 0; continue; }
    const r0 = parsed.rows[i0], r1 = parsed.rows[i1];
    values[i] = Math.hypot((r1[m.X] - r0[m.X]) * scale, (r1[m.Y] - r0[m.Y]) * scale, (r1[m.Z] - r0[m.Z]) * scale) / span;
  }
  return values;
}
export function computeChannelStats(parsed) {
  const n = parsed.rows.length;
  return parsed.columns.map((column, c) => {
    let min = Infinity, max = -Infinity, sum = 0, count = 0, nanCount = 0, sq = 0;
    for (let f = 0; f < n; f++) {
      const v = parsed.rows[f][c];
      if (Number.isFinite(v)) { if (v < min) min = v; if (v > max) max = v; sum += v; count++; }
      else nanCount++;
    }
    const mean = count ? sum / count : Number.NaN;
    for (let f = 0; f < n; f++) { const v = parsed.rows[f][c]; if (Number.isFinite(v)) sq += (v - mean) ** 2; }
    return { column, min: count ? min : null, max: count ? max : null, mean: count ? mean : null, std: count > 1 ? Math.sqrt(sq / (count - 1)) : 0, nanCount };
  });
}

export function computeBounds(parsed) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  const step = Math.max(1, Math.floor(parsed.rows.length / 60));
  for (let f = 0; f < parsed.rows.length; f += step) {
    const row = parsed.rows[f];
    for (const item of parsed.items) {
      const m = parsed.itemMap[item];
      if (!('X' in m && 'Y' in m && 'Z' in m)) continue;
      const x = row[m.X], y = row[m.Y], z = row[m.Z];
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
    }
  }
  if (!Number.isFinite(minX)) return { cx: 0, cy: 0, cz: 0, minZ: -80, radius: 120 };
  return {
    cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, cz: (minZ + maxZ) / 2, minZ,
    radius: Math.max(40, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.55),
  };
}

export function projectPoint3D(x, y, z, bounds, cam, width, height) {
  const dx = x - (bounds.cx + cam.panX), dy = y - (bounds.cy + cam.panY), dz = z - (bounds.cz + cam.panZ);
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const rx = dx * cy - dy * sy, ry = dx * sy + dy * cy;
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const depth = rx * cp - dz * sp + cam.dist;
  if (depth < 5) return null;
  const scale = (Math.min(width, height) * 1.15) / depth;
  return { sx: width * 0.5 + ry * scale, sy: height * 0.52 - (rx * sp + dz * cp) * scale, depth, scale };
}

export function escapeCsvCell(value) {
  const s = String(value);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function buildFullCsv(parsed) {
  const lines = [['frame', 'time_s', ...parsed.columns].map(escapeCsvCell).join(',')];
  for (let f = 0; f < parsed.rows.length; f++) {
    const row = parsed.rows[f], out = [f, (f / parsed.sampleRate).toFixed(6)];
    for (let c = 0; c < parsed.columns.length; c++) out.push(Number.isFinite(row[c]) ? row[c] : '');
    lines.push(out.join(','));
  }
  return lines.join('\n');
}

export function buildPlottedCsv(parsed, plotted) {
  if (!Array.isArray(plotted) || plotted.length === 0) {
    throw new Error('At least one plotted series is required for plotted CSV export.');
  }
  const lines = [['frame', 'time_s', ...plotted.map((p) => p.label)].map(escapeCsvCell).join(',')];
  for (let f = 0; f < parsed.rows.length; f++) {
    const out = [f, (f / parsed.sampleRate).toFixed(6)];
    for (const s of plotted) out.push(Number.isFinite(s.values[f]) ? s.values[f].toFixed(6) : '');
    lines.push(out.join(','));
  }
  return lines.join('\n');
}

/** Build structured metadata payload; zero-PII by default unless opted in. */
export function buildMetadataPayload(parsed, { includeHeaderMeta = false } = {}) {
  const integrity = computeIntegrity(parsed);
  const payload = {
    sample_rate_hz: parsed.sampleRate, units: parsed.units,
    observed_rows: integrity.observedRows, declared_samples: integrity.declaredSamples,
    sample_count_delta: integrity.sampleDelta, observed_columns: integrity.observedCols,
    declared_items: parsed.declaredItems, declared_subitems: parsed.declaredSubitems,
    column_count_delta: integrity.colDelta, malformed_rows: integrity.malformedRows,
    integrity_ok: integrity.ok, items: parsed.items, columns: parsed.columns,
  };
  if (includeHeaderMeta) {
    payload.file_name = String(parsed.fileName).split(/[/\\]/).pop() || 'capture.rw3';
    payload.header_metadata = parsed.meta;
  }
  return payload;
}

/** Generate a deterministic 240-frame synthetic 12-sensor golf swing fixture. */
export function generateDemoRW3() {
  const n = 240;
  const items = ['Club', 'Head', 'UprBody', 'Pelvis', 'RUprArm', 'RHand', 'LUprArm', 'LHand', 'RShin', 'RFoot', 'LShin', 'LFoot'];
  const subs = ['X', 'Y', 'Z', 'Xx', 'Xy', 'Xz', 'Yx', 'Yy', 'Yz'];
  const cols = items.flatMap((it) => subs.map((s) => `${it}|${s}`));
  const lines = [
    '[Version]', '5.0\tSynthetic Demo Fixture', '[Units]', 'cms', '[Sample Rate]', '240.00',
    '[Samples]', String(n), '[Event Channels]', '0', '[Items]', '12', '[Subitems]', '9',
    '[Data]', `${cols.join('\t')}\t`,
  ];
  const rotZ = (x, y, a) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  for (let f = 0; f < n; f++) {
    const t = f / (n - 1);
    const ang = t < 0.55
      ? -Math.PI * 0.5 - 2.35 * (0.5 - 0.5 * Math.cos(Math.PI * (t / 0.55)))
      : t < 0.72
        ? (() => { const u = (t - 0.55) / 0.17; return -Math.PI * 0.5 - 2.35 + 2.55 * u * u * (3 - 2 * u); })()
        : -Math.PI * 0.5 + 0.2 + 2.15 * Math.sin(((t - 0.72) / 0.28) * Math.PI * 0.5);
    const torso = 0.35 * Math.sin(ang + Math.PI * 0.5), pelvis = 0.22 * Math.sin(ang + Math.PI * 0.5);
    const [lShX, lShY] = rotZ(4, 18, torso), [rShX, rShY] = rotZ(4, -18, torso);
    const hx = 45 + 10 * Math.cos(ang) + 8 * Math.sin(torso), hy = 52 * Math.cos(ang), hz = 18 + 52 * Math.sin(ang);
    const cAng = ang - 0.28 * Math.sin(ang + Math.PI * 0.5);
    const cx = hx + 18 * Math.cos(cAng + 0.3), cy = hy + 95 * Math.cos(cAng), cz = hz + 95 * Math.sin(cAng);
    const dl = Math.hypot(cx - hx, cy - hy, cz - hz) || 1;
    const ux = (cx - hx) / dl, uy = (cy - hy) / dl, uz = (cz - hz) / dl;
    const pos = {
      Club: [cx, cy, cz, ux, uy, uz, -uy, ux, 0], Head: [30, 0, 74, 1, 0, 0, 0, 1, 0],
      UprBody: [22, 0, 56, Math.cos(torso), Math.sin(torso), 0, -Math.sin(torso), Math.cos(torso), 0],
      Pelvis: [12, 0, 12, Math.cos(pelvis), Math.sin(pelvis), 0, -Math.sin(pelvis), Math.cos(pelvis), 0],
      RUprArm: [22 + rShX, rShY, 42, 1, 0, 0, 0, 1, 0], RHand: [hx + 2, hy - 3, hz + 2, 1, 0, 0, 0, 1, 0],
      LUprArm: [22 + lShX, lShY, 42, 1, 0, 0, 0, 1, 0], LHand: [hx, hy, hz, 1, 0, 0, 0, 1, 0],
      RShin: [16, -18, -42, 1, 0, 0, 0, 1, 0], RFoot: [22, -22, -80, 1, 0, 0, 0, 1, 0],
      LShin: [16, 18, -42, 1, 0, 0, 0, 1, 0], LFoot: [22, 22, -80, 1, 0, 0, 0, 1, 0],
    };
    lines.push(items.flatMap((it) => pos[it].map((v) => v.toFixed(4))).join('\t'));
  }
  return lines.join('\n');
}
