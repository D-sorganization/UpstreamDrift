import { useEffect, useState } from 'react';
import { locateFrame, type FrameLoop, type GifClock } from './gifClock';

function initialPlay() {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? null : { from: 0 };
}

/** Each user transport action establishes a new origin. Renders never reset elapsed time. */
export function useGifReplay(clock: GifClock) {
  const [frame, setFrame] = useState(0);
  const [loop, setLoop] = useState<FrameLoop>({ first: 0, last: clock.count - 1 });
  const [speed, setSpeed] = useState(1);
  const [play, setPlay] = useState(initialPlay);

  useEffect(() => {
    if (!play || clock.count === 1) return;
    const origin = performance.now();
    let timer: number;
    const schedule = (remaining: number) => {
      // Browser timeout arguments are signed 32-bit integers.
      timer = window.setTimeout(
        tick,
        Math.min(2_147_483_647, Math.max(1, Math.ceil(remaining / speed))),
      );
    };
    const tick = () => {
      const elapsed = (performance.now() - origin) * speed;
      const cursor = locateFrame(clock, loop, play.from, elapsed);
      setFrame(cursor.frame);
      schedule(cursor.remaining);
    };
    const initial = locateFrame(clock, loop, play.from, 0);
    schedule(initial.remaining);
    return () => window.clearTimeout(timer);
  }, [clock, play, loop, speed]);

  function seek(index: number) {
    setPlay(null);
    setFrame(index);
  }

  function resume() {
    const from = frame < loop.first || frame > loop.last ? loop.first : frame;
    setFrame(from);
    setPlay({ from });
  }

  function restart() {
    setLoop({ first: 0, last: clock.count - 1 });
    setFrame(0);
    setPlay({ from: 0 });
  }

  function mark(range: FrameLoop) {
    setPlay(null);
    setLoop(range);
  }

  function changeSpeed(rate: number) {
    setSpeed(rate);
    if (play) setPlay({ from: frame });
  }

  return {
    frame,
    loop,
    speed,
    playing: play !== null && clock.count > 1,
    seek,
    resume,
    restart,
    mark,
    changeSpeed,
  };
}
