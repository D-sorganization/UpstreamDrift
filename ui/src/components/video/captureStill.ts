/** A coach-selected still uses the player's seek clock in seconds. */
export interface Still {
  readonly time: number;
  readonly jpeg: string;
  readonly label: string;
  readonly cue: string;
}

export const MAX_STILLS = 8;
const LONG_EDGE = 1152;
const JPEG_PREFIX = 'data:image/jpeg;base64,';

export function playerTime(time: number): string {
  return time.toFixed(3) + ' s';
}

export function requireJpeg(data: string): string {
  if (!data.startsWith(JPEG_PREFIX) || data.length === JPEG_PREFIX.length) {
    throw new Error('Unable to capture an embedded JPEG. Try another clip.');
  }
  return data;
}

/** Return a fresh collection in playback order. */
export function orderStills(frames: readonly Still[]): Still[] {
  return [...frames].sort((a, b) => a.time - b.time);
}

/** Copy a decoded, stationary video image. Never seek or change playback. */
export function captureStill(video: HTMLVideoElement, frames: readonly Still[]): Still[] {
  if (frames.length >= MAX_STILLS) throw new Error('Remove a still before adding more than eight.');
  if (!video.paused) throw new Error('Pause the clip at the position you want to save.');
  if (video.seeking) throw new Error('Wait for the seek to finish and try again.');
  const { videoWidth, videoHeight, currentTime: time } = video;
  if (video.error || video.readyState < video.HAVE_CURRENT_DATA || !videoWidth || !videoHeight) {
    throw new Error('Wait for a decoded video frame or choose a playable clip.');
  }
  if (!Number.isFinite(time) || time < 0) throw new Error('No valid player time is available.');
  if (frames.some((frame) => playerTime(frame.time) === playerTime(time))) {
    throw new Error('This player time is already in the sequence.');
  }
  const scale = Math.min(1, LONG_EDGE / Math.max(videoWidth, videoHeight));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(videoWidth * scale));
  canvas.height = Math.max(1, Math.round(videoHeight * scale));
  const context = canvas.getContext('2d');
  if (!context) throw new Error('This browser cannot draw video to a canvas.');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  const jpeg = requireJpeg(canvas.toDataURL('image/jpeg', 0.9));
  return orderStills([...frames, { time, jpeg, label: '', cue: '' }]);
}
