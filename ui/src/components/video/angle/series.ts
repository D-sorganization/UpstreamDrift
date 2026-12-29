/** The video detector reports included angles in radians. */
export interface Reading {
  timestamp: number;
  confidence: number;
  joint_angles: Record<string, number>;
}
export type Unit = 'rad' | 'deg';

const toDisplay = (rad: number, unit: Unit) => (unit === 'rad' ? rad : (rad * 180) / Math.PI);
const validKey = (name: string) => /^[A-Za-z][A-Za-z0-9_]*$/.test(name);

export function angleName(key: string) {
  if (key === 'trunk_rotation') return 'Shoulder–hip line angle';
  const text = key.replace(/_flexion$/, '_angle').replace(/_/g, ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function validScore(value: number) {
  return Number.isFinite(value) && value >= 0 && value <= 1;
}

export function formatAngle(rad: number | null, unit: Unit) {
  if (rad === null) return '—';
  const value = toDisplay(rad, unit);
  const rounded = Number(value.toFixed(unit === 'deg' ? 1 : 3));
  return (
    (rounded < 0 ? '−' : '') +
    Math.abs(rounded).toFixed(unit === 'deg' ? 1 : 3) +
    (unit === 'deg' ? '°' : ' rad')
  );
}

/** Acos-based estimates are unsigned and in [0, π]. Do not clamp invalid data. */
export function angleAt(poses: Reading[], key: string, i: number) {
  const value = poses[i]?.joint_angles[key];
  return Number.isFinite(value) && value >= 0 && value <= Math.PI ? value : null;
}

export function channels(poses: Reading[]) {
  if (
    !poses.every(
      ({ timestamp: t }, i) => Number.isFinite(t) && t >= 0 && (!i || t > poses[i - 1].timestamp),
    )
  )
    return [];
  const keys = new Set<string>();
  poses.forEach((pose, i) => {
    for (const key of Object.keys(pose.joint_angles)) {
      if (validKey(key) && angleAt(poses, key, i) !== null) keys.add(key);
    }
  });
  return [...keys];
}

interface Point {
  time: number;
  rad: number;
  index: number;
}

/** Preserve every measured dot. Break the line across missing rows or gaps over 100 ms. */
export function angleSeries(poses: Reading[], key: string) {
  const runs: Point[][] = [];
  poses.forEach(({ timestamp: time }, index) => {
    const rad = angleAt(poses, key, index);
    if (rad === null) return;
    const run = runs[runs.length - 1];
    const last = run?.[run.length - 1];
    if (!last || last.index !== index - 1 || time - last.time > 0.1 + 1e-12) runs.push([]);
    runs[runs.length - 1].push({ time, rad, index });
  });
  return runs;
}

export function difference(poses: Reading[], key: string, current: number, pin: number) {
  const a = angleAt(poses, key, current),
    b = angleAt(poses, key, pin);
  return a === null || b === null ? null : a - b;
}

export function atTime(poses: Reading[], time: number) {
  return poses.reduce(
    (best, row, i) =>
      Math.abs(row.timestamp - time) + 1e-12 < Math.abs(poses[best].timestamp - time) ? i : best,
    0,
  );
}

export function guideBand(low: string, high: string): [number, number] | null {
  const a = Number(low),
    b = Number(high);
  return low.trim() && high.trim() && a >= 0 && a < b && b <= 180
    ? [(a * Math.PI) / 180, (b * Math.PI) / 180]
    : null;
}

/** Only numeric cells and identifier-based headings, no free text or formulas. */
export function angleCsv(poses: Reading[], selected: string[], unit: Unit, pin: number) {
  const available = new Set(channels(poses));
  const keys = [...new Set(selected)].filter((k) => available.has(k));
  const header = [
    'time_s',
    'frame_confidence',
    'is_pin',
    ...keys.flatMap((k) => [k + '_' + unit, k + '_change_' + unit]),
  ];
  const rows = poses.map(({ timestamp, confidence }, i) => {
    const values = keys
      .flatMap((k) => [angleAt(poses, k, i), difference(poses, k, i, pin)])
      .map((v) => (v === null ? '' : toDisplay(v, unit)));
    return [timestamp, validScore(confidence) ? confidence : '', Number(i === pin), ...values];
  });
  return [header, ...rows].map((row) => row.join(',')).join('\r\n') + '\r\n';
}
