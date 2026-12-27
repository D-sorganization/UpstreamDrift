import { useEffect, useRef, useState } from 'react';

/** Favor frame timestamps during playback. A paused cursor is a requested media time. */
export function useSignalPlayer(initial: number) {
  const ref = useRef<HTMLVideoElement>(null);
  const [duration, setDuration] = useState(0);
  const [time, setTime] = useState(0);
  const [error, setError] = useState('');
  const [running, setRunning] = useState(false);
  const [pending, setPending] = useState(false);
  const [presented, setPresented] = useState<number>();
  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    let callback: number | undefined;
    let generation = 0;
    function stop() {
      generation++;
      if (callback !== undefined) video?.cancelVideoFrameCallback(callback);
      callback = undefined;
    }
    function schedule() {
      if (!video?.requestVideoFrameCallback) return;
      const scheduled = ++generation;
      // A retired callback may already be queued when the user seeks again.
      callback = video.requestVideoFrameCallback((_, data) => {
        if (scheduled === generation) frame(data);
      });
    }
    function frame(data: VideoFrameCallbackMetadata) {
      callback = undefined;
      if (!video) return;
      setPresented(data.mediaTime);
      if (video.paused) return;
      if (!video.seeking) {
        setTime(data.mediaTime);
      }
      schedule();
    }
    function start() {
      stop();
      setRunning(true);
      schedule();
    }
    function paused() {
      if (!video?.seeking) stop();
      setRunning(false);
    }
    function update() {
      if (video && callback === undefined && !video.paused) {
        setTime(video.currentTime);
      }
    }
    function seeking() {
      setPending(true);
      setPresented(undefined);
      if (video?.paused && video.requestVideoFrameCallback) {
        stop();
        schedule();
      }
    }
    function settled() {
      if (!video?.seeking) setPending(false);
    }
    video.addEventListener('seeking', seeking);
    video.addEventListener('seeked', settled);
    video.addEventListener('play', start);
    video.addEventListener('pause', paused);
    video.addEventListener('timeupdate', update);
    return () => {
      stop();
      video.removeEventListener('seeking', seeking);
      video.removeEventListener('seeked', settled);
      video.removeEventListener('play', start);
      video.removeEventListener('pause', paused);
      video.removeEventListener('timeupdate', update);
    };
  }, []);
  function seek(target: number) {
    const video = ref.current;
    if (!video || !Number.isFinite(target) || !Number.isFinite(video.duration)) return;
    video.pause();
    const position = Math.min(video.duration, Math.max(0, target));
    video.currentTime = position;
    setTime(position);
    setPresented(undefined);
    setPending(video.seeking);
  }
  function ready() {
    const span = ref.current?.duration;
    if (!span || !Number.isFinite(span)) {
      setError('This video has no finite duration.');
      return;
    }
    setDuration(span);
    seek(initial);
  }
  function toggle() {
    const video = ref.current;
    if (!video) return;
    if (!video.paused) {
      seek(time);
      return;
    }
    setError('');
    void video.play().catch((cause: unknown) => {
      if (!(cause instanceof DOMException && cause.name === 'AbortError'))
        setError('Cannot play this video.');
    });
  }
  function fail() {
    setDuration(0);
    setError('The browser could not decode this video.');
  }
  return { ref, time, duration, error, running, pending, presented, ready, toggle, seek, fail };
}
