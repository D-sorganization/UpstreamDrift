import { cropWindow, type Target } from './window';

export interface FrameSize {
  width: number;
  height: number;
}

export type LensState = FrameSize | 'waiting' | 'error';

/** Bound the backing store independently of the clip resolution. */
function context(canvas: HTMLCanvasElement, width: number, height: number) {
  const scale = Math.min(1, 960 / Math.max(width, height));
  const w = Math.max(1, Math.round(width * scale));
  const h = Math.max(1, Math.round(height * scale));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');
  return ctx;
}

/** One decoded source. Do not seek, copy overlays, retain frames or start another player. */
export function watchFrames(
  video: HTMLVideoElement,
  source: string,
  overview: HTMLCanvasElement,
  detail: HTMLCanvasElement,
  focus: () => { target: Target; zoom: number },
  update: (state: LensState) => void,
) {
  let disposed = false;
  let blocked = false;
  let handle: number | undefined;
  let state: LensState | undefined;
  function blank(reason: 'waiting' | 'error') {
    if (state === reason) return;
    for (const canvas of [overview, detail]) {
      canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
    }
    state = reason;
    update(reason);
  }
  function paint() {
    if (disposed || blocked) return;
    if (video.error) return blank('error');
    const { videoWidth: width, videoHeight: height } = video;
    if ((video.currentSrc || video.src) !== source || !width || !height
        || video.seeking || video.readyState < video.HAVE_CURRENT_DATA) {
      return blank('waiting');
    }
    try {
      const { target, zoom } = focus();
      const { left, top, size } = cropWindow(width, height, target, zoom);
      const full = context(overview, width, height);
      const crop = context(detail, 960, 960);
      full.drawImage(video, 0, 0, overview.width, overview.height);
      crop.drawImage(video, left, top, size, size, 0, 0, detail.width, detail.height);
      if (typeof state !== 'object' || state.width !== width || state.height !== height) {
        state = { width, height };
        update(state);
      }
    } catch {
      blank('error');
    }
  }

  function resume() { blocked = false; paint(); }
  function wait() { blocked = true; blank('waiting'); }
  function fail() { blocked = true; blank('error'); }
  function present() {
    if (disposed) return;
    paint();
    handle = video.requestVideoFrameCallback(present);
  }
  const events: Record<string, () => void> = {
    seeking: wait, emptied: wait, waiting: wait, error: fail,
    seeked: resume, loadeddata: resume, playing: resume, canplay: resume,
    resize: paint, pause: paint, ended: paint,
  };
  if (typeof video.requestVideoFrameCallback === 'function') {
    handle = video.requestVideoFrameCallback(present);
  } else {
    events.timeupdate = paint;
  }
  for (const [name, listener] of Object.entries(events)) video.addEventListener(name, listener);
  paint();
  return {
    paint,
    dispose() {
      disposed = true;
      for (const [name, listener] of Object.entries(events)) video.removeEventListener(name, listener);
      if (handle !== undefined) video.cancelVideoFrameCallback?.(handle);
    },
  };
}
