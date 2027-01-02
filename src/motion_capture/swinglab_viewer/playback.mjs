/** Advance in source frames. Pause long stalls instead of racing to catch up. */
export function playbackAdvance(elapsedMs, sampleRate, speed) {
  if (![elapsedMs, sampleRate, speed].every(Number.isFinite) || sampleRate <= 0 || speed <= 0)
    throw new Error('Playback requires a finite clock and positive rate and speed');
  return Math.min(500, Math.max(0, elapsedMs)) * sampleRate * speed / 1000;
}
