import { span, type Point, type Size } from '../geometry';

export const rows = 192;
export const limit = 600;
export interface Slice {
  seconds: number;
  presented: number;
  pixels: Uint8ClampedArray;
}
export interface Strip {
  frames: Slice[];
  positions: number[];
  width: number;
  missed: number;
  unverified: number;
}

/** Map a line in intrinsic image coordinates onto x=0.5, from y=0 to y=rows. */
export function lineTransform({ width, height }: Size, start: Point, end: Point) {
  if (![width, height].every((n) => Number.isSafeInteger(n) && n > 0))
    throw new RangeError('Wait for a decoded picture.');
  function coordinate(n: number, size: number) {
    if (!(n >= 0 && n <= size)) throw new RangeError('The line is outside the video.');
    return Math.max(0.5, Math.min(size - 0.5, n));
  }
  const inside = ([x, y]: Point): Point => [coordinate(x, width), coordinate(y, height)];
  const p = inside(start),
    q = inside(end);
  const length = span(p, q);
  if (length < 4) throw new RangeError('Draw a longer line, at least four image pixels.');
  const x = (q[0] - p[0]) / length,
    y = (q[1] - p[1]) / length;
  const scale = rows / length;
  return [
    y,
    x * scale,
    -x,
    y * scale,
    0.5 - y * p[0] + x * p[1],
    -scale * (x * p[0] + y * p[1]),
  ] as const;
}

export function checkFrame({ seconds, presented, pixels }: Slice, last?: Slice) {
  if (
    !Number.isFinite(seconds) ||
    seconds < 0 ||
    !Number.isSafeInteger(presented) ||
    presented < 1 ||
    pixels.length !== 4 * rows
  )
    throw new RangeError('Cannot read this presentation. Try another clip.');
  if (last && (seconds <= last.seconds || presented <= last.presented))
    throw new RangeError('Playback restarted or changed direction. Capture again.');
}

/** Columns follow callback order. A break is a separator, never an estimate of elapsed time. */
export function sequence(frames: Slice[]): Strip {
  if (frames.length < 2 || frames.length > limit)
    throw new RangeError('Capture between two and ' + limit + ' presented pictures.');
  let width = 0,
    missed = 0;
  const positions = frames.map((frame, i) => {
    const last = frames[i - 1];
    checkFrame(frame, last);
    if (last && frame.presented > last.presented + 1) {
      missed += frame.presented - last.presented - 1;
      width++;
    }
    return width++;
  });
  return { frames, positions, width, missed, unverified: 0 };
}

/** Pick the nearest actual column center. A tap on the divider selects the earlier picture. */
export function columnAt({ positions, width }: Strip, fraction: number) {
  if (!Number.isFinite(fraction)) throw new RangeError('Select a position on the strip.');
  const target = Math.min(width - 1, Math.max(0, Math.floor(fraction * width)));
  let i = 0;
  while (i + 1 < positions.length && positions[i + 1] <= target) i++;
  return i;
}

export function paint({ frames, positions, width }: Strip, changes: boolean) {
  const buffer = new Uint8ClampedArray(4 * rows * width);
  const first = frames[0].pixels;
  frames.forEach(({ pixels }, i) => {
    for (let y = 0; y < rows; y++) {
      const to = 4 * (y * width + positions[i]);
      for (let ch = 0; ch < 3; ch++) {
        const from = y * 4 + ch;
        buffer[to + ch] = changes ? Math.abs(pixels[from] - first[from]) : pixels[from];
      }
      buffer[to + 3] = 255;
    }
  });
  return buffer;
}
