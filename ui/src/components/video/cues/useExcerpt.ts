import { useCallback, useEffect, useRef, useState } from 'react';
import { repeat } from './loop';

export function useExcerpt() {
  const player = useRef<HTMLVideoElement>(null);
  const cleanup = useRef<(() => void) | null>(null);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [mode, change] = useState<'paused' | 'playing' | 'looping'>('paused');
  const [error, report] = useState('');
  const request = useRef(0);
  const pause = useCallback(() => {
    request.current++;
    cleanup.current?.();
    cleanup.current = null;
    player.current?.pause();
    change('paused');
  }, []);
  useEffect(() => {
    const video = player.current;
    const counter = request;
    function hidden() {
      if (document.hidden) pause();
    }
    document.addEventListener('visibilitychange', hidden);
    return () => {
      document.removeEventListener('visibilitychange', hidden);
      counter.current++;
      cleanup.current?.();
      video?.pause();
    };
  }, [pause]);
  function seek(t: number) {
    pause();
    const el = player.current;
    if (!el || !Number.isFinite(t) || !Number.isFinite(el.duration)) return;
    el.currentTime = Math.min(el.duration, Math.max(t, 0));
    setTime(el.currentTime);
    report('');
  }
  function ready(t: number) {
    const n = player.current?.duration;
    if (!n || !Number.isFinite(n)) {
      report('Choose a video with a known duration.');
      return;
    }
    setDuration(n);
    seek(t);
  }
  function fail() {
    pause();
    report('Cannot play this clip. Try another format.');
  }
  function play(start?: number, end?: number | null) {
    const video = player.current;
    if (!video || !duration) return;
    pause();
    report('');
    const ticket = request.current;
    const rejected = () => {
      if (request.current === ticket) fail();
    };
    if (start !== undefined && end != null) {
      change('looping');
      cleanup.current = repeat(video, start, end, rejected);
    } else {
      change('playing');
      void video.play().catch(rejected);
    }
  }
  return { player, time, duration, error, mode, pause, seek, play, ready, fail, setTime };
}
