import type { reviewClock } from './reviewClock';

type Media = Pick<
  HTMLVideoElement,
  'currentTime' | 'playbackRate' | 'play' | 'pause' | 'ended' | 'paused' | 'seeking'
>;
export type Position = { offset: number; playing: boolean; error?: string };

// Let both decoders advance normally. Repeated seeks can starve a slow decoder.
const DRIFT_LIMIT_S = 0.05;

/** One primary clock, two native decoders. A pause invalidates pending play promises. */
export function pairTransport(
  a: Media,
  b: Media,
  clock: ReturnType<typeof reviewClock>,
  report: (state: Position) => void,
) {
  let generation = 0;
  let raf: number | undefined;
  const origin = clock.at(0);
  let offset = 0;

  function stop() {
    generation++;
    if (raf !== undefined) cancelAnimationFrame(raf);
    raf = undefined;
    a.pause();
    b.pause();
  }
  function place(seconds: number) {
    const point = clock.at(seconds);
    offset = point.offset;
    a.currentTime = point.a;
    b.currentTime = point.b;
  }
  function seek(seconds: number) {
    stop();
    place(seconds);
    report({ offset, playing: false });
  }
  function pause() {
    seek(a.currentTime - origin.a);
  }
  function tick(id: number) {
    if (id !== generation) return;
    const target = clock.at(a.currentTime - origin.a);
    if (target.offset >= clock.last || a.ended || b.ended) {
      seek(clock.last);
      return;
    }
    if (a.paused || b.paused) {
      pause();
      return;
    }
    if (!b.seeking && Math.abs(b.currentTime - target.b) > DRIFT_LIMIT_S) b.currentTime = target.b;
    offset = target.offset;
    report({ offset, playing: true });
    raf = requestAnimationFrame(() => tick(id));
  }
  async function play(speed: number) {
    const id = ++generation;
    if (raf !== undefined) cancelAnimationFrame(raf);
    if (offset >= clock.last) place(clock.first);
    report({ offset, playing: true });
    try {
      a.playbackRate = speed;
      b.playbackRate = speed;
      await Promise.all([a.play(), b.play()]);
      if (id === generation) raf = requestAnimationFrame(() => tick(id));
    } catch {
      if (id !== generation) return;
      stop();
      place(offset);
      report({
        offset,
        playing: false,
        error: 'Could not play both videos. Check the files or try another speed.',
      });
    }
  }
  return { seek, pause, play, stop };
}
