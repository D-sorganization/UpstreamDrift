/** GIF presentation time. These durations do not identify motion capture samples. */
import type { MatchedSwingAnimationInfo } from '@/api/matchedSwings';

export type FrameLoop = Readonly<{ first: number; last: number }>;
export type GifClock = Readonly<{
  starts: readonly number[];
  count: number;
  width: number;
  height: number;
}>;

function positive(value: number): boolean {
  return Number.isSafeInteger(value) && value > 0;
}

/** One prefix sum for the whole run. starts[count] is the exclusive end. */
export function buildGifClock(info: MatchedSwingAnimationInfo): GifClock {
  if (
    info?.schema_version !== 'matched-swing-animation/1' ||
    !positive(info.width) ||
    !positive(info.height) ||
    !positive(info.frame_count) ||
    !Array.isArray(info.durations_ms) ||
    info.durations_ms.length !== info.frame_count
  ) {
    throw new Error('Invalid animation metadata');
  }
  const starts = [0];
  for (const duration of info.durations_ms) {
    const next = starts[starts.length - 1] + duration;
    if (!positive(duration) || !positive(next)) throw new Error('Invalid animation frame duration');
    starts.push(next);
  }
  return { starts, count: info.frame_count, width: info.width, height: info.height };
}

/** Resolve an absolute elapsed presentation time, even across several missed loops. */
export function locateFrame(clock: GifClock, loop: FrameLoop, from: number, elapsed: number) {
  const { first, last } = loop;
  if (
    ![first, last, from].every(Number.isSafeInteger) ||
    first < 0 ||
    last >= clock.count ||
    from < first ||
    from > last ||
    !Number.isFinite(elapsed) ||
    elapsed < 0
  )
    throw new RangeError('Invalid GIF playback window');
  const { starts } = clock;
  const begin = starts[first];
  const period = starts[last + 1] - begin;
  const time = begin + ((starts[from] - begin + elapsed) % period);
  let lo = first,
    hi = last;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (starts[mid] <= time) lo = mid;
    else hi = mid - 1;
  }
  return { frame: lo, remaining: starts[lo + 1] - time };
}

/** Keep at most five future frame images mounted alongside the visible frame. */
export function warmFrames(current: number, loop: FrameLoop, playing: boolean): number[] {
  const result = [current];
  const count = loop.last - loop.first + 1;
  if (playing) {
    for (let step = 1; step < Math.min(count, 6); step++) {
      result.push(loop.first + ((current - loop.first + step) % count));
    }
  }
  return result;
}
