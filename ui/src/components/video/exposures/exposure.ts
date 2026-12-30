/** Local, requested video times. They do not identify sensor samples. */
export type Exposure = { ms: number; image: HTMLCanvasElement };
export type Mode = 'blend' | 'darken' | 'lighten';
export const MAX_EXPOSURES = 7;

function checkTimes(times: number[]) {
  if (
    times.length < 2 ||
    times.length > MAX_EXPOSURES ||
    times.some((t, i) => !Number.isSafeInteger(t) || t < 0 || (i > 0 && t <= times[i - 1]))
  )
    throw new RangeError('Choose a later end or reduce the number or spacing of exposures.');
}

export function plan(duration: number, end: number, step: number, count: number) {
  if (
    !Number.isFinite(duration) ||
    end >= duration * 1000 ||
    !Number.isInteger(count) ||
    count < 2 ||
    count > MAX_EXPOSURES ||
    !Number.isSafeInteger(step) ||
    step <= 0
  )
    throw new RangeError('Choose a valid interval within the clip.');
  const times = Array.from({ length: count }, (_, i) => end - (count - 1 - i) * step);
  checkTimes(times);
  return times;
}

export function size(width: number, height: number) {
  if (![width, height].every((n) => Number.isSafeInteger(n) && n > 0))
    throw new RangeError('No video picture available.');
  const ratio = Math.min(1, 1280 / Math.max(width, height));
  return [Math.max(1, Math.round(width * ratio)), Math.max(1, Math.round(height * ratio))] as const;
}

export function compose(
  context: CanvasRenderingContext2D,
  rows: Exposure[],
  mode: Mode,
  history: number,
) {
  checkTimes(rows.map((row) => row.ms));
  if (!(history >= 0 && history <= 100))
    throw new RangeError('Choose a history strength from 0 to 100%.');
  const last = rows.length - 1;
  context.save();
  try {
    context.globalCompositeOperation = 'source-over';
    if (mode === 'blend') {
      // Online mean of the earlier pictures, followed by the chosen final weight.
      rows.forEach(({ image }, i) => {
        context.globalAlpha = i === last ? 1 - history / 100 : 1 / (i + 1);
        context.drawImage(image, 0, 0);
      });
    } else {
      context.globalAlpha = 1;
      context.drawImage(rows[last].image, 0, 0);
      context.globalCompositeOperation = mode;
      context.globalAlpha = history / 100;
      for (const row of rows.slice(0, last)) context.drawImage(row.image, 0, 0);
    }
  } finally {
    context.restore();
  }
}

function waitForPicture(video: HTMLVideoElement, signal: AbortSignal, start: () => void) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted();
    const listeners = new AbortController();
    const opts = { signal: listeners.signal };
    const timer = setTimeout(
      () => finish(new Error('Video seek timed out. Try a shorter clip.')),
      12000,
    );
    function finish(error?: unknown) {
      clearTimeout(timer);
      listeners.abort();
      if (error) reject(error);
      else resolve();
    }
    const ready = () => {
      if (!video.seeking && video.readyState >= 2) finish();
    };
    for (const event of ['loadeddata', 'seeked', 'canplay'])
      video.addEventListener(event, ready, opts);
    video.addEventListener(
      'error',
      () => finish(new Error('Cannot decode the selected clip.')),
      opts,
    );
    signal.addEventListener('abort', () => finish(signal.reason), opts);
    try {
      start();
    } catch (error) {
      finish(error);
    }
  });
}

/** Use an independent decoder. No seek or playback command targets the visible source. */
export async function decode(
  source: string,
  times: number[],
  signal: AbortSignal,
): Promise<Exposure[]> {
  if (!source.startsWith('blob:')) throw new TypeError('Select a local video.');
  checkTimes(times);
  signal.throwIfAborted();
  const video = document.createElement('video');
  video.preload = 'auto';
  video.muted = true;
  video.playsInline = true;
  const rows: Exposure[] = [];
  try {
    await waitForPicture(video, signal, () => {
      video.src = source;
    });
    const { videoWidth, videoHeight } = video;
    const [width, height] = size(videoWidth, videoHeight);
    if (!(times[times.length - 1] < video.duration * 1000))
      throw new RangeError('End is outside the recording.');
    for (const ms of times) {
      signal.throwIfAborted();
      if (video.currentTime !== ms / 1000)
        await waitForPicture(video, signal, () => {
          video.currentTime = ms / 1000;
        });
      signal.throwIfAborted();
      if (video.videoWidth !== videoWidth || video.videoHeight !== videoHeight)
        throw new Error('Use a clip with a constant picture size.');
      const image = document.createElement('canvas');
      image.width = width;
      image.height = height;
      const ctx = image.getContext('2d', { alpha: false });
      if (!ctx) throw new Error('Cannot prepare this picture.');
      ctx.drawImage(video, 0, 0, width, height);
      rows.push({ ms, image });
    }
    return rows;
  } finally {
    video.removeAttribute('src');
    video.load();
  }
}
