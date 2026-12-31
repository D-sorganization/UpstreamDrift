/** Image coordinates start at the top left, with y increasing downwards. */
export type Point = Readonly<{ x: number; y: number }>;
type Size = { width: number; height: number };
export type Marks = readonly (Point | undefined)[];
type Transform = { u: number; v: number; x: number; y: number };

// Short baselines amplify a one-pixel placement error in the scale and angle.
export const MIN_SPAN = 12;

export function snapshotSize(width: number, height: number): Size | null {
  if (![width, height].every((n) => Number.isSafeInteger(n) && n > 0)) return null;
  const ratio = Math.min(1, 1440 / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * ratio)),
    height: Math.max(1, Math.round(height * ratio)),
  };
}

export function locate(bounds: PointBounds, still: Size, x: number, y: number): Point | null {
  const dx = (x - bounds.left) / bounds.width;
  const dy = (y - bounds.top) / bounds.height;
  if (!(dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1)) return null;
  return { x: dx * still.width, y: dy * still.height };
}

type PointBounds = Size & { left: number; top: number };
function delta(p: Point, q: Point) {
  return { x: q.x - p.x, y: q.y - p.y };
}

export function baseline([p, q]: Marks): number | null {
  return p && q ? Math.hypot(p.x - q.x, p.y - q.y) : null;
}

export function repeatsAnchor([first, second, check]: Marks) {
  return (
    !!check &&
    [first, second].some(
      (anchor) => anchor && Math.hypot(anchor.x - check.x, anchor.y - check.y) < 1,
    )
  );
}

export function project({ u, v, x, y }: Transform, p: Point): Point {
  return { x: u * p.x - v * p.y + x, y: v * p.x + u * p.y + y };
}

/** Fit B onto A by complex division. Only the first two pairs set the transform. */
export function align(target: Marks, source: Marks) {
  const [a, b, checkA] = target;
  const [c, d, checkB] = source;
  const spanA = baseline(target);
  const spanB = baseline(source);
  if (
    !a ||
    !b ||
    !c ||
    !d ||
    !checkA ||
    !checkB ||
    !spanA ||
    !spanB ||
    spanA < MIN_SPAN ||
    spanB < MIN_SPAN ||
    repeatsAnchor(target) ||
    repeatsAnchor(source)
  )
    return null;
  const p = delta(a, b);
  const q = delta(c, d);
  const divisor = q.x * q.x + q.y * q.y;
  const u = (p.x * q.x + p.y * q.y) / divisor;
  const v = (p.y * q.x - p.x * q.y) / divisor;
  const offset = delta(project({ u, v, x: 0, y: 0 }, c), a);
  const matrix = { u, v, ...offset };
  const mapped = project(matrix, checkB);
  const error = Math.hypot(mapped.x - checkA.x, mapped.y - checkA.y);
  if (!Number.isFinite(error)) return null;
  return {
    ...matrix,
    mapped,
    error,
    fraction: error / spanA,
    scale: Math.hypot(u, v),
    degrees: (Math.atan2(v, u) * 180) / Math.PI,
  };
}
