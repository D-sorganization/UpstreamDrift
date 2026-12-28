import { useState, useEffect, useCallback, type RefObject } from 'react';

export interface Detection {
  timestamp: number;
  confidence: number;
}

export function validPoseClock(poses: Detection[]) {
  return poses.every(
    ({ timestamp: t }, i) => Number.isFinite(t) && t >= 0 && (!i || t > poses[i - 1].timestamp),
  );
}

/** Binary insertion point with the earlier detection winning a tie. */
export function locate(poses: Detection[], time: number, toleranceMs: number) {
  let left = 0;
  let right = poses.length;
  while (left < right) {
    const mid = Math.floor((left + right) / 2);
    if (poses[mid].timestamp < time) left = mid + 1;
    else right = mid;
  }
  const before = left - 1;
  const after = left;
  const nearest =
    before >= 0 &&
    (after === poses.length ||
      time - poses[before].timestamp <= poses[after].timestamp - time + 1e-12)
      ? before
      : after;
  const sample = poses[nearest];
  const offset = sample ? sample.timestamp - time : NaN;
  const index = Math.abs(offset) <= toleranceMs / 1000 + 1e-12 ? nearest : -1;
  return {
    index,
    nearest,
    offset,
    previous: index < 0 ? before : index - 1,
    next: index < 0 ? after : index + 1,
  };
}

/** Use presented media timestamps while running and the seek target while paused. */
export function usePosePlayback(videoRef: RefObject<HTMLVideoElement | null>, poses?: Detection[]) {
  const [time, setTime] = useState(0);
  const [tolerance, setTolerance] = useState(25);
  const sync = useCallback(() => {
    const video = videoRef.current;
    if (video) setTime(video.currentTime);
  }, [videoRef]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !poses?.length) return;
    video.addEventListener('seeked', sync);
    let active = true;
    let id: number | undefined;
    const frame: VideoFrameRequestCallback = (_now, { mediaTime }) => {
      if (!active) return;
      if (!video.seeking) setTime(video.paused ? video.currentTime : mediaTime);
      id = video.requestVideoFrameCallback(frame);
    };
    if (typeof video.requestVideoFrameCallback === 'function')
      id = video.requestVideoFrameCallback(frame);
    return () => {
      active = false;
      video.removeEventListener('seeked', sync);
      if (id !== undefined) video.cancelVideoFrameCallback?.(id);
    };
  }, [poses, sync, videoRef]);

  function update() {
    if (poses && typeof videoRef.current?.requestVideoFrameCallback !== 'function') sync();
  }
  function seek(i: number) {
    const video = videoRef.current;
    const target = poses?.[i]?.timestamp;
    if (!video || target === undefined) return;
    video.pause();
    video.currentTime = target;
    sync();
  }
  return {
    time,
    tolerance,
    setTolerance,
    sync,
    update,
    seek,
    ...locate(poses ?? [], time, tolerance),
  };
}
