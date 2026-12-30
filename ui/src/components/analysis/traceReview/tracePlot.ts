import type { Point } from './traceSamples';

/** A gap ends a stroke. Keep the measured x coordinate even on irregular clocks. */
export function graph(lines: Point[][], windowMs: number) {
  let low = Infinity;
  let high = -Infinity;
  const first = Math.max(-windowMs, Math.min(...lines.map((line) => line[0].ms)));
  const last = Math.min(windowMs, Math.max(...lines.map((line) => line[line.length - 1].ms)));
  const inWindow = ({ ms }: Point) => ms >= first - 1e-8 && ms <= last + 1e-8;
  const visible = lines.map((line) => line.filter(inWindow));
  for (const line of visible) {
    for (const { value } of line) {
      if (value === null) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  if (!Number.isFinite(high - low) || last <= first) return null;
  // Round outward with one extra decimal place for a short, legible scale.
  const tick = 10 ** Math.floor(Math.log10(high - low)) / 10;
  if (tick > 0) {
    const bottom = Math.floor(low / tick) * tick;
    const top = Math.ceil(high / tick) * tick;
    if (Number.isFinite(top - bottom)) [low, high] = [bottom, top];
  }
  const x = (ms: number) => 1000 * ((ms - first) / (last - first));
  const y = (v: number) => (high === low ? 110 : 206 - 192 * ((v - low) / (high - low)));
  const paths = visible.map((line) => {
    let start = true;
    let path = '';
    for (const { ms, value } of line) {
      if (value === null) {
        start = true;
        continue;
      }
      // The zero-length line gives isolated samples a round cap.
      path += `${start ? 'M' : 'L'}${x(ms).toFixed(2)} ${y(value).toFixed(2)}${start ? 'l0 0' : ''}`;
      start = false;
    }
    return path;
  });
  return { paths, low, high, first, last, x, y, visible, inWindow };
}

export function selectTime(e: React.PointerEvent<SVGSVGElement>, start: number, end: number) {
  const rect = e.currentTarget.getBoundingClientRect();
  const f = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  return start + f * (end - start);
}
