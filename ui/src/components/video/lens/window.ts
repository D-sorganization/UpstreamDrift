export interface Target {
  readonly x: number;
  readonly y: number;
}

export const CENTER: Target = { x: 0.5, y: 0.5 };
export const MAX_ZOOM = 8;

const clamp = (n: number, upper = 1) => Math.min(upper, Math.max(0, n));

/** The navigator canvas has the image's aspect ratio and no letterbox. */
export function pointerTarget(
  box: Pick<DOMRect, 'left' | 'top' | 'width' | 'height'>,
  x: number,
  y: number,
): Target | null {
  const u = (x - box.left) / box.width;
  const v = (y - box.top) / box.height;
  if (box.width <= 0 || box.height <= 0 || !Number.isFinite(u) || !Number.isFinite(v)) {
    return null;
  }
  return { x: clamp(u), y: clamp(v) };
}

/** Square in source pixels. Only the window shifts near an edge, never the selected point. */
export function cropWindow(width: number, height: number, target: Target, zoom: number) {
  if (![width, height].every((n) => Number.isInteger(n) && n > 0)
      || ![target.x, target.y].every((n) => n >= 0 && n <= 1)
      || !(zoom >= 1 && zoom <= MAX_ZOOM)) {
    throw new RangeError('Invalid video crop');
  }
  const size = Math.max(1, Math.round(Math.min(width, height) / zoom));
  const x = target.x * width;
  const y = target.y * height;
  const left = clamp(Math.round(x - size / 2), width - size);
  const top = clamp(Math.round(y - size / 2), height - size);
  return { left, top, size, targetX: (x - left) / size, targetY: (y - top) / size };
}
