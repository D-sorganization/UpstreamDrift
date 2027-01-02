/** Advance in source frames. Pause long stalls instead of racing to catch up. */
export function playbackAdvance(elapsedMs, sampleRate, speed) {
  if (![elapsedMs, sampleRate, speed].every(Number.isFinite) || sampleRate <= 0 || speed <= 0)
    throw new Error('Playback requires a finite clock and positive rate and speed');
  return Math.min(500, Math.max(0, elapsedMs)) * sampleRate * speed / 1000;
}

/** Advance by wall-clock time between frames so synchronous render work does not halve playback speed. */
export function createPlaybackStep({ startTime, startFrame, lastFrame, sampleRate, speed, onFrame, onEnd }) {
  let previous = startTime, cursor = startFrame === lastFrame ? 0 : startFrame;
  return (now) => {
    cursor += playbackAdvance(now - previous, sampleRate, speed);
    previous = now;
    if (cursor >= lastFrame) { onEnd(); return false; }
    onFrame(Math.floor(cursor));
    return true;
  };
}

