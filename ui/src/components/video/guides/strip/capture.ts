import type { Point, Size } from '../geometry';
import { checkFrame, limit, lineTransform, rows, sequence, type Slice, type Strip } from './strip';

interface Listener {
  done: (strip: Strip) => void;
  error: (message: string) => void;
}
export interface Session {
  stop: () => void;
  dispose: () => void;
}

function sampler(image: Size, points: readonly Point[]) {
  if (points.length !== 2) throw new RangeError('Choose a completed line.');
  const transform = lineTransform(image, points[0], points[1]);
  const canvas = document.createElement('canvas');
  canvas.width = 1;
  canvas.height = rows;
  const ctx = canvas.getContext('2d', { willReadFrequently: true, alpha: false });
  if (!ctx) throw new Error('Cannot prepare the strip.');
  ctx.imageSmoothingEnabled = false;
  ctx.setTransform(...transform);
  return (video: HTMLVideoElement, seconds: number) => {
    if (
      video.readyState < 2 ||
      video.videoWidth !== image.width ||
      video.videoHeight !== image.height
    )
      throw new Error('The video picture changed. Check the line and capture again.');
    // Under load the player can already show a later frame than the callback.
    // Draw from a single frozen picture and check its microsecond timestamp.
    const frame = new VideoFrame(video);
    try {
      if (frame.displayWidth !== image.width || frame.displayHeight !== image.height)
        throw new Error('This frame uses a different display grid.');
      if (
        !Number.isSafeInteger(frame.timestamp) ||
        !Number.isFinite(seconds) ||
        Math.abs(frame.timestamp - seconds * 1e6) > 1
      )
        return null;
      ctx.drawImage(frame, 0, 0);
      return ctx.getImageData(0, 0, 1, rows).data;
    } finally {
      frame.close();
    }
  };
}

/** Capture an uninterrupted forward pass through the current player. */
export function startCapture(
  video: HTMLVideoElement,
  image: Size,
  points: readonly Point[],
  listener: Listener,
): Session {
  if (
    typeof VideoFrame !== 'function' ||
    typeof video.requestVideoFrameCallback !== 'function' ||
    typeof video.cancelVideoFrameCallback !== 'function'
  )
    throw new Error('This browser cannot verify video timestamps.');
  if (video.seeking || video.readyState < 2 || video.ended || video.playbackRate <= 0)
    throw new Error('Pause on a playable picture before the end, then capture again.');
  const sample = sampler(image, points);
  const events = new AbortController();
  const opts = { signal: events.signal };
  const frames: Slice[] = [];
  let unverified = 0;
  let pending: number | undefined;
  function dispose() {
    if (events.signal.aborted) return;
    events.abort();
    if (pending !== undefined) video.cancelVideoFrameCallback(pending);
    video.pause();
  }
  function fail(cause: unknown) {
    if (events.signal.aborted) return;
    dispose();
    listener.error(cause instanceof Error ? cause.message : 'Cannot capture this clip.');
  }
  function stop() {
    if (events.signal.aborted) return;
    if (frames.length < 2) {
      fail(
        new Error(
          unverified
            ? 'Too few verified timestamps. Try slower playback or a different clip.'
            : 'Capture at least two pictures. Start earlier or play longer.',
        ),
      );
      return;
    }
    dispose();
    listener.done({ ...sequence(frames), unverified });
  }
  const record: VideoFrameRequestCallback = (_now, { mediaTime, presentedFrames }) => {
    if (events.signal.aborted) return;
    pending = undefined;
    if (video.seeking) {
      stop();
      return;
    }
    try {
      const pixels = sample(video, mediaTime);
      if (pixels) {
        const next = { seconds: mediaTime, presented: presentedFrames, pixels };
        checkFrame(next, frames[frames.length - 1]);
        frames.push(next);
      } else unverified++;
      if (frames.length + unverified >= limit) stop();
      else pending = video.requestVideoFrameCallback(record);
    } catch (cause) {
      fail(cause);
    }
  };
  for (const event of ['pause', 'ended', 'seeking']) video.addEventListener(event, stop, opts);
  video.addEventListener('error', () => fail(new Error('Cannot decode this video.')), opts);
  try {
    pending = video.requestVideoFrameCallback(record);
    void video.play().catch(() => fail(new Error('Playback failed. Try playing the video first.')));
  } catch (cause) {
    dispose();
    throw cause;
  }
  return { stop, dispose };
}
