import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { Button } from '@/components/ui/Button';
import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { watchFrames, type FrameSize, type LensState } from './paint';
import { CENTER, MAX_ZOOM, cropWindow, pointerTarget } from './window';

interface Props {
  source: string;
  player: RefObject<HTMLVideoElement | null>;
}

function seekClip(player: HTMLVideoElement, seconds: number) {
  if (seconds >= 0 && seconds <= player.duration) player.currentTime = seconds;
}

function Transport({ video }: { video: HTMLVideoElement }) {
  const [paused, setPaused] = useState(video.paused);
  const [time, setTime] = useState(video.currentTime);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const update = () => {
      setPaused(video.paused);
      setTime(video.currentTime);
    };
    const events = ['play', 'pause', 'timeupdate', 'durationchange', 'seeked'];
    events.forEach((name) => video.addEventListener(name, update));
    return () => events.forEach((name) => video.removeEventListener(name, update));
  }, [video]);

  function seek(seconds: number) {
    seekClip(video, seconds);
    // Do not wait for the decoder. A slider reset to the old time loses key presses.
    setTime(video.currentTime);
  }

  async function toggle() {
    setFailed(false);
    if (!video.paused) return video.pause();
    try {
      await video.play();
    } catch {
      setFailed(true);
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <Button onClick={toggle}>{paused ? 'Play' : 'Pause'}</Button>
      {Number.isFinite(video.duration) && video.duration > 0 && (
        <input
          aria-label="Player time in seconds" type="range" min={0} max={video.duration}
          step="any" value={time} className="min-w-16 flex-1"
          onChange={(e) => seek(e.currentTarget.valueAsNumber)}
        />
      )}
      <span className="tabular-nums">Player {time.toFixed(3)} s</span>
      {failed && <p role="alert">Could not play this clip.</p>}
    </div>
  );
}

function LensDialog({ video, source, close }: {
  video: HTMLVideoElement; source: string; close: () => void;
}) {
  const overview = useRef<HTMLCanvasElement>(null);
  const detail = useRef<HTMLCanvasElement>(null);
  const [frame, setFrame] = useState<LensState>('waiting');
  // Keep the last dimensions while seeking so the scrubber stays under the pointer.
  const [image, setImage] = useState<FrameSize | null>(null);
  const [target, setTarget] = useState(CENTER);
  const [zoom, setZoom] = useState(3);
  const focus = useRef({ target, zoom });
  const session = useRef<ReturnType<typeof watchFrames> | null>(null);

  useLayoutEffect(() => {
    focus.current = { target, zoom };
    session.current?.paint();
  }, [target, zoom]);

  useLayoutEffect(() => {
    if (!overview.current || !detail.current) return;
    const running = watchFrames(video, source, overview.current, detail.current, () => focus.current, (next) => {
      if (typeof next === 'object') setImage(next);
      setFrame(next);
    });
    session.current = running;
    return () => {
      running.dispose();
      session.current = null;
    };
  }, [video, source]);

  function point(event: PointerEvent<HTMLCanvasElement>) {
    if (typeof frame !== 'object' || !event.isPrimary) return;
    const canvas = event.currentTarget;
    if (event.type === 'pointerdown' && event.button === 0) canvas.setPointerCapture(event.pointerId);
    if (!canvas.hasPointerCapture(event.pointerId)) return;
    const next = pointerTarget(canvas.getBoundingClientRect(), event.clientX, event.clientY);
    if (next) setTarget(next);
  }
  const ready = typeof frame === 'object';
  const crop = image && cropWindow(image.width, image.height, target, zoom);
  // The page hides whichever controls panel is not in use at this width. Keep the dialog outside.
  return createPortal(
    <dialog
      ref={nativeDialogRef} onCancel={close} aria-label="Detail Lens"
      className="m-auto max-h-[95dvh] w-[min(96vw,66rem)] space-y-2 overflow-y-auto rounded-xl border border-token-border bg-canvas p-3 text-token-text backdrop:bg-black/80 sm:space-y-4 sm:p-5"
    >
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold">Detail Lens</h2>
        <Button variant="secondary" onClick={close}>Close Lens</Button>
      </header>
      <p className="text-sm text-token-muted">
        Tap or drag to aim. The target stays fixed. No tracking or measurement.
      </p>
      <div className="relative">
        {!ready && (
          <p role={frame === 'error' ? 'alert' : 'status'}
            className={image ? 'absolute inset-0 z-10 grid place-items-center bg-canvas' : ''}>
            {frame === 'error' ? 'Could not draw the video frame.' : 'Waiting for a decoded frame…'}
          </p>
        )}
        <div className={image ? 'grid items-center gap-3 sm:grid-cols-2' : 'hidden'}>
          <figure className="min-w-0 space-y-2">
            <figcaption className="text-sm font-medium">Full frame</figcaption>
            <div
              className="relative mx-auto w-full [--lens-h:25dvh] sm:[--lens-h:50dvh]"
              style={image ? { maxWidth: `calc(var(--lens-h) * ${image.width / image.height})` } : undefined}
            >
              <canvas
                ref={overview} aria-label="Full frame and crop window"
                aria-disabled={!ready}
                className="block h-auto w-full touch-none cursor-crosshair"
                style={image ? { aspectRatio: image.width / image.height } : undefined}
                onPointerDown={point} onPointerMove={point}
              />
              {crop && image && (
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute ring-2 ring-white outline outline-1 outline-black"
                  style={{
                    left: 100 * crop.left / image.width + '%', top: 100 * crop.top / image.height + '%',
                    width: 100 * crop.size / image.width + '%', height: 100 * crop.size / image.height + '%',
                  }}
                />
              )}
            </div>
          </figure>
          <figure className="min-w-0 space-y-2">
            <figcaption className="text-sm font-medium tabular-nums">
              Detail · {crop?.size} × {crop?.size} source pixels
            </figcaption>
            <div className="relative mx-auto w-full max-w-[29dvh] overflow-hidden sm:max-w-[50dvh]">
              <canvas ref={detail} aria-label="Magnified area" className="block aspect-square w-full" />
              {crop && (
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute size-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white ring-1 ring-black"
                  style={{ left: crop.targetX * 100 + '%', top: crop.targetY * 100 + '%' }}
                />
              )}
            </div>
          </figure>
        </div>
      </div>
      <Transport video={video} />
      <div className="grid gap-3 rounded-lg bg-surface p-3 text-sm sm:grid-cols-3">
        <label>
          Zoom · {zoom}×
          <input aria-label="Zoom" type="range" min={1} max={MAX_ZOOM} step={0.5} value={zoom}
            onChange={(e) => setZoom(e.currentTarget.valueAsNumber)} className="block w-full" />
        </label>
        {(['x', 'y'] as const).map((axis) => {
          const label = axis === 'x' ? 'Horizontal target' : 'Vertical target';
          return (
            <label key={axis}>
              {label} · {Math.round(target[axis] * 100)}%
              <input type="range" aria-label={label} min={0} max={100} step={0.1} value={target[axis] * 100}
                onChange={(e) => setTarget({ ...target, [axis]: e.currentTarget.valueAsNumber / 100 })}
                className="block w-full" />
            </label>
          );
        })}
      </div>
      <Button variant="secondary" onClick={() => setTarget(CENTER)}>Recenter</Button>
    </dialog>,
    document.body,
  );
}

function LensControl({ player, source }: Props) {
  const [video, setVideo] = useState<HTMLVideoElement | null>(null);
  return (
    <>
      <Button size="sm" className="w-full" variant="secondary" aria-haspopup="dialog"
        onClick={() => setVideo(player.current)}>
        Detail Lens
      </Button>
      {video && <LensDialog video={video} source={source} close={() => setVideo(null)} />}
    </>
  );
}

/** A new clip cannot inherit a dialog or pixel selection from a previous one. */
export function VideoLens(props: Props) {
  return <LensControl key={props.source} {...props} />;
}
