import { span } from '../geometry';
import type { Mark } from '../marks';

export interface GuideLength {
  number: number;
  pixels: number;
  colour: string;
}

export function lineLengths(marks: readonly Mark[]): GuideLength[] {
  return marks.flatMap(({ tool, points, colour }, index) => {
    if (tool !== 'Line' || points.length !== 2) return [];
    const pixels = span(points[0], points[1]);
    return Number.isFinite(pixels) && pixels >= 1 ? [{ number: index + 1, pixels, colour }] : [];
  });
}

export function decimal(value: string): number | null {
  const n = Number(value.replace(',', '.'));
  return Number.isFinite(n) && /^(?:\d+[.,]?\d*|[.,]\d+)$/.test(value) ? n : null;
}

export interface Estimate {
  value: number;
  low: number;
  high: number;
}

/**
 * Each endpoint may move independently within a source-pixel disk.
 * By the triangle inequality each length can change by at most two radii.
 * Treat the supplied reference length as exact. No probability model.
 */
export function compareLengths(
  reference: number,
  target: number,
  radius: number,
  known = 1,
): Estimate | null {
  const margin = 2 * radius;
  if (
    ![reference, target, radius, known].every(Number.isFinite) ||
    reference <= margin ||
    target <= 0 ||
    radius < 0 ||
    known <= 0
  )
    return null;
  const estimate = {
    value: (target / reference) * known,
    low: (Math.max(0, target - margin) / (reference + margin)) * known,
    high: ((target + margin) / (reference - margin)) * known,
  };
  return Number.isFinite(estimate.high) && estimate.value > 0 ? estimate : null;
}
