/** Display-pixel geometry for centered, object-fit: contain video. */
export type Point = readonly [number, number];
export interface Size {
  width: number;
  height: number;
}

/** Invert SVG xMidYMid meet and reject taps outside the actual image. */
export function imagePoint(
  box: Size & { left: number; top: number },
  image: Size,
  [x, y]: Point,
): Point | null {
  if (![box.width, box.height, image.width, image.height].every((n) => Number.isFinite(n) && n > 0))
    return null;
  const scale = Math.min(box.width / image.width, box.height / image.height);
  const u = (x - box.left - (box.width - image.width * scale) / 2) / scale;
  const v = (y - box.top - (box.height - image.height * scale) / 2) / scale;
  return u >= 0 && v >= 0 && u <= image.width && v <= image.height ? [u, v] : null;
}

export function span(a: Point, b: Point) {
  return Math.hypot(b[0] - a[0], b[1] - a[1]);
}

/** Interior angle in degrees, without assuming a camera calibration or a body segment. */
export function angleAt(a: Point, vertex: Point, b: Point): number | null {
  if (span(a, vertex) < 1 || span(vertex, b) < 1) return null;
  const x = a[0] - vertex[0],
    y = a[1] - vertex[1];
  const u = b[0] - vertex[0],
    v = b[1] - vertex[1];
  return (Math.atan2(Math.abs(x * v - y * u), x * u + y * v) * 180) / Math.PI;
}

/** Acute inclination to the image horizontal, independent of endpoint order. */
export function lineTilt(a: Point, b: Point): number | null {
  return span(a, b) < 1
    ? null
    : (Math.atan2(Math.abs(a[1] - b[1]), Math.abs(a[0] - b[0])) * 180) / Math.PI;
}

export function stepCursor([x, y]: Point, key: string, image: Size, fine: boolean): Point {
  const dx = fine ? 1 : Math.max(1, Math.round(image.width / 100));
  const dy = fine ? 1 : Math.max(1, Math.round(image.height / 100));
  switch (key) {
    case 'ArrowUp':
      return [x, Math.max(0, y - dy)];
    case 'ArrowDown':
      return [x, Math.min(image.height, y + dy)];
    case 'ArrowLeft':
      return [Math.max(0, x - dx), y];
    case 'ArrowRight':
      return [Math.min(image.width, x + dx), y];
    default:
      return [x, y];
  }
}
