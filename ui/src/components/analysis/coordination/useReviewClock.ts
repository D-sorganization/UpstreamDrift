import { useEffect, useState } from 'react';

/** Animate a normalized elapsed-time cursor. Each user seek pauses the review. */
export function useReviewClock(duration: number) {
  const [progress, setProgress] = useState(0);
  const [speed, setSpeed] = useState(0.25);
  const [repeat, setRepeat] = useState(false);
  const [origin, setOrigin] = useState<number | null>(null);

  useEffect(() => {
    if (origin === null) return;
    const start = performance.now();
    let request: number;
    function draw(now: number) {
      const offset = (Math.max(0, now - start) * speed) / (duration * 1000);
      const value = (origin ?? 0) + offset;
      if (value >= 1 && !repeat) {
        setProgress(1);
        setOrigin(null);
        return;
      }
      setProgress(value % 1);
      request = requestAnimationFrame(draw);
    }
    request = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(request);
  }, [duration, origin, repeat, speed]);

  function seek(value: number) {
    setOrigin(null);
    setProgress(value);
  }
  function toggle() {
    if (origin !== null) {
      setOrigin(null);
      return;
    }
    const from = progress >= 1 ? 0 : progress;
    setProgress(from);
    setOrigin(from);
  }
  function rate(value: number) {
    setSpeed(value);
    if (origin !== null) setOrigin(progress);
  }
  function loop(value: boolean) {
    setRepeat(value);
    if (origin !== null) setOrigin(progress);
  }
  return { progress, speed, repeat, playing: origin !== null, toggle, rate, loop, seek };
}
