/** Best-effort preview on the media clock. Never modify the main player. */
export function repeat(video: HTMLVideoElement, start: number, end: number, failed: () => void) {
  if (
    ![start, end, video.duration].every(Number.isFinite) ||
    start < 0 ||
    end <= start ||
    end > video.duration
  )
    throw new RangeError('Choose a valid interval.');
  let disposed = false;
  let ticket = 0;
  function stop() {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(ticket);
    video.removeEventListener('ended', restart);
    video.pause();
  }
  function restart() {
    video.currentTime = start;
    void video.play().catch(() => {
      if (!disposed) {
        stop();
        failed();
      }
    });
  }
  function watch() {
    if (disposed) return;
    if (!video.ended && !video.seeking && (video.currentTime >= end || video.currentTime < start))
      video.currentTime = start;
    ticket = requestAnimationFrame(watch);
  }
  video.addEventListener('ended', restart);
  restart();
  ticket = requestAnimationFrame(watch);
  return stop;
}
