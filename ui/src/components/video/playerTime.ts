/** A browser seek uses the media clock in seconds, independent of the annotation grid. */
export function returnToPlayer(
  player: HTMLVideoElement | null,
  source: string,
  seconds: number | null,
) {
  if (
    !player ||
    !source ||
    player.src !== source ||
    player.currentSrc !== source ||
    player.error ||
    player.readyState < 1 ||
    !Number.isFinite(player.duration) ||
    player.duration <= 0
  )
    throw new Error('Wait for the original video to load before returning to it.');
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0 || seconds > player.duration)
    throw new RangeError('Choose a settled position within the recording.');
  try {
    player.pause();
    player.currentTime = seconds;
  } catch {
    throw new Error('The player could not seek to this position. Try another time.');
  }
}
