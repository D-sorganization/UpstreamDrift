import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { onGrid, type Draft } from './motion';

export function useTracePlayer(player: RefObject<HTMLVideoElement | null>, initial: Draft | null) {
  const video = useRef<HTMLVideoElement | null>(null);
  const bind = useCallback((element: HTMLVideoElement | null) => {
    video.current = element;
  }, []);
  const [draft, update] = useState(initial);
  const [ms, setMs] = useState(0);
  const [duration, setDuration] = useState(0);
  const [speed, setSpeed] = useState(0.5);
  const [playing, setPlaying] = useState(false);
  const [seeking, setSeeking] = useState(true);
  const [error, setError] = useState('');
  const [invalid, fail] = useState(false);
  const origin = useRef(0);

  useEffect(() => {
    const main = player.current;
    main?.pause();
    origin.current = main?.currentTime ?? 0;
  }, [player]);

  useEffect(() => {
    const el = video.current;
    if (!el || !playing) return;
    let active = true;
    let id: number | undefined;
    const frame = (_: number, metadata: VideoFrameCallbackMetadata) => {
      if (!active) return;
      if (!el.seeking)
        setMs(Math.floor(1000 * Math.min(metadata.mediaTime, el.currentTime) + 1e-6));
      id = el.requestVideoFrameCallback(frame);
    };
    if (el.requestVideoFrameCallback) id = el.requestVideoFrameCallback(frame);
    return () => {
      active = false;
      if (id !== undefined) el.cancelVideoFrameCallback?.(id);
    };
  }, [playing]);

  function size() {
    const el = video.current;
    if (!el?.videoWidth || !el.videoHeight) return;
    update((prev) => onGrid(prev, { width: el.videoWidth, height: el.videoHeight }));
  }
  function seek(target: number) {
    const el = video.current;
    if (!el || !Number.isFinite(el.duration)) return;
    el.pause();
    const seconds = Math.max(0, Math.min(el.duration, target / 1000));
    if (seconds === el.currentTime && !el.seeking) {
      setMs(Math.round(seconds * 1000));
      setSeeking(el.readyState < 2);
      return;
    }
    setSeeking(true);
    el.currentTime = seconds;
    setMs(Math.round(seconds * 1000));
  }
  function sync() {
    const el = video.current;
    if (!el || el.seeking || el.readyState < 2) return;
    setMs(Math.round(el.currentTime * 1000));
    setSeeking(false);
  }
  function unavailable() {
    fail(true);
    setError('Preview unavailable. You can still export saved points.');
  }
  function metadata() {
    const el = video.current;
    if (
      !el ||
      !Number.isFinite(el.duration) ||
      el.duration <= 0 ||
      !el.videoWidth ||
      !el.videoHeight
    ) {
      unavailable();
      return;
    }
    size();
    setDuration(Math.round(1000 * el.duration));
    seek(origin.current * 1000);
  }
  async function toggle() {
    const el = video.current;
    if (!el) return;
    if (playing) {
      el.pause();
      return;
    }
    if (el.ended) seek(0);
    try {
      setError('');
      el.playbackRate = speed;
      await el.play();
    } catch {
      setError('Playback unavailable at this speed. Try another rate or step manually.');
    }
  }
  function rate(next: number) {
    const el = video.current;
    if (!el) return;
    try {
      el.playbackRate = next;
      setSpeed(next);
      setError('');
    } catch {
      setError('The player cannot use that speed.');
    }
  }
  const events = {
    onLoadedMetadata: metadata,
    onLoadedData: sync,
    onResize: size,
    onError: unavailable,
    onSeeking: () => setSeeking(true),
    onSeeked: sync,
    onPlay: () => setPlaying(true),
    onPause: () => {
      setPlaying(false);
      sync();
    },
    onEnded: () => {
      setPlaying(false);
      sync();
    },
    onTimeUpdate: () => {
      const el = video.current;
      if (el && !el.seeking && !el.requestVideoFrameCallback)
        setMs(Math.floor(el.currentTime * 1000));
    },
  };
  function pausedSeconds() {
    const el = video.current;
    if (!el || el.error || el.seeking || !el.paused || el.readyState < 2) return null;
    return el.currentTime;
  }
  function pausedTime() {
    const seconds = pausedSeconds();
    return seconds === null ? null : Math.round(seconds * 1000);
  }
  return {
    bind,
    pausedSeconds,
    pausedTime,
    events,
    draft,
    update,
    ms,
    playing,
    seeking,
    duration,
    seek,
    toggle,
    speed,
    rate,
    error,
    invalid,
  };
}
export type TracePlayer = Omit<ReturnType<typeof useTracePlayer>, 'bind' | 'events'>;
