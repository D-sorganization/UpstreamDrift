/** Bidirectional, manual registration of a GolfMetrics clock to the same swing on film. */
import { sample, type Clip, type Point } from '@/components/analysis/traceReview/traceSamples';

/** Time in video seconds. The event name identifies the recorded sample. */
export type Pin = { event: string; video: number };

const epsilon = 1e-9;

function recorded(clip: Clip, pin: Pin, duration: number) {
  const index = clip.events.get(pin.event);
  if (index === undefined) throw new RangeError('Choose a recorded event.');
  if (!Number.isFinite(pin.video) || pin.video < 0 || pin.video > duration)
    throw new RangeError('Choose a position in the video.');
  return clip.times[index];
}

function within(value: number, low: number, high: number) {
  if (!Number.isFinite(value) || value < low - epsilon || value > high + epsilon) return null;
  return Math.max(low, Math.min(high, value));
}

/** A single pin translates the clocks. A pair measures the rate only inside its interval. */
export function connect(clip: Clip, duration: number, first: Pin, last?: Pin) {
  if (!Number.isFinite(duration) || duration <= 0) throw new RangeError('Load a finite clip.');
  const origin = recorded(clip, first, duration);
  const end = last ? recorded(clip, last, duration) : clip.times[clip.times.length - 1];
  const start = last ? origin : clip.times[0];
  if (last && (end <= origin || last.video <= first.video))
    throw new RangeError('The second event must be later on both clocks.');
  const rate = last ? (end - origin) / (last.video - first.video) : 1;
  // Same bounds as the capture rig reference comparison.
  if (rate < 0.25 - epsilon || rate > 4 + epsilon)
    throw new RangeError('Choose events with a recorded to video rate between 0.25× and 4×.');
  const left = last ? first.video : 0;
  const right = last ? last.video : duration;
  return {
    origin,
    end,
    rate,
    duration,
    bracketed: Boolean(last),
    toTrace(video: number) {
      const t = within(video, left, right);
      return t === null ? null : within(origin + (t - first.video) * rate, start, end);
    },
    toVideo(time: number) {
      const t = within(time, start, end);
      return t === null ? null : within(first.video + (t - origin) / rate, left, right);
    },
  };
}

export type Clock = ReturnType<typeof connect>;

/** Signed residual in video ms, observed minus predicted. Never alters the fit. */
export function holdout(clip: Clip, clock: Clock, check: Pin) {
  const time = recorded(clip, check, clock.duration);
  if (time === clock.origin || (clock.bracketed && time === clock.end))
    throw new RangeError('Select an independent event at a different sample.');
  const expected = clock.toVideo(time);
  if (expected === null || clock.toTrace(check.video) === null)
    throw new RangeError('Check an event inside the aligned interval.');
  return (check.video - expected) * 1000;
}

/** Keep measured rows separate from path breaks so stepping visits only real samples. */
export function signal(clip: Clip, key: string, clock: Clock, maxStepMs: number) {
  const channel = clip.channels.get(key);
  if (!channel) throw new RangeError('Choose a scalar measurement.');
  if (!Number.isFinite(maxStepMs) || maxStepMs <= 0)
    throw new RangeError('Choose a positive gap limit.');
  const samples: Point[] = [],
    path: Point[] = [];
  let min: Point | undefined;
  let max: Point | undefined;
  for (const [i, t] of clip.times.entries()) {
    const video = clock.toVideo(t);
    if (video === null) continue;
    const value = channel.values[i];
    const point = { ms: video * 1000, value };
    const prev = samples[samples.length - 1];
    if (prev && (point.ms - prev.ms) * clock.rate > maxStepMs + epsilon)
      path.push({ ms: (prev.ms + point.ms) / 2, value: null });
    path.push(point);
    samples.push(point);
    if (value === null) continue;
    if (value < (min?.value ?? Infinity)) min = point;
    if (value > (max?.value ?? -Infinity)) max = point;
  }
  return { channel, samples, path, min, max, clock, maxStepMs };
}

export type Signal = ReturnType<typeof signal>;

/** Offset in recorded ms, sample minus mapped video time. No filling or edge extension. */
export function observe(trace: Signal, video: number) {
  if (trace.clock.toTrace(video) === null) return null;
  const rows = trace.samples;
  const t = within(video * 1000, rows[0].ms, rows[rows.length - 1].ms);
  if (t === null) return null;
  const row = sample(rows, t);
  if (!row) return null;
  const offsetMs = (row.ms - t) * trace.clock.rate;
  if (Math.abs(offsetMs) > trace.maxStepMs / 2 + epsilon) return null;
  return { ...row, offsetMs };
}

export function signed(n: number) {
  if (Math.abs(n) < 0.005) return '0.00 ms';
  return (n > 0 ? '+' : '') + n.toFixed(2) + ' ms';
}
