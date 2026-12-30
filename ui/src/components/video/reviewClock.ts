/** Seconds on the browser media timeline. A mark is chosen by the coach. */
export type MarkedClip = Readonly<{ duration: number; mark: number }>;

function requireMark({ duration, mark }: MarkedClip) {
  if (
    !Number.isFinite(duration) ||
    duration <= 0 ||
    !Number.isFinite(mark) ||
    mark < 0 ||
    mark > duration
  )
    throw new RangeError('Choose a moment within a playable video.');
}

/** Zero is the common event. Keep elapsed time and clamp to the true overlap. */
export function reviewClock(a: MarkedClip, b: MarkedClip) {
  requireMark(a);
  requireMark(b);
  const first = Math.max(-a.mark, -b.mark) || 0;
  const last = Math.min(a.duration - a.mark, b.duration - b.mark);
  if (last <= first) throw new RangeError('The marks leave no overlap. Adjust one mark.');
  function at(seconds: number) {
    if (!Number.isFinite(seconds)) throw new RangeError('Choose a finite time offset.');
    const offset = Math.max(first, Math.min(last, seconds));
    return {
      offset,
      a: Math.min(a.duration, a.mark + offset),
      b: Math.min(b.duration, b.mark + offset),
    };
  }
  return { first, last, at };
}
