import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent, type RefObject } from 'react';
import { Button } from '@/components/ui/Button';
import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { watchFrames, type LensState } from './paint';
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
          onChange={(e) => seekClip(video, e.currentTarget.valueAsNumber)}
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
    const running = watchFrames(video, source, overview.current, detail.current, () => focus.current, setFrame);
    session.current = running;
    return () => {
      running.dispose();
      session.current = null;
    };
  }, [video, source]);

  function point(event: PointerEvent<HTMLCanvasElement>) {
    if (!event.isPrimary) return;
    const canvas = event.currentTarget;
    if (event.type === 'pointerdown' && event.button === 0) canvas.setPointerCapture(event.pointerId);
    if (!canvas.hasPointerCapture(event.pointerId)) return;
    const next = pointerTarget(canvas.getBoundingClientRect(), event.clientX, event.clientY);
    if (next) setTarget(next);
  }
  const image = typeof frame === 'object' ? frame : null;
  const crop = image && cropWindow(image.width, image.height, target, zoom);
  return (
    <dialog
      ref={nativeDialogRef} onCancel={close} aria-label="Detail Lens"
      className="m-auto max-h-[95dvh] w-[min(96vw,66rem)] space-y-4 overflow-y-auto rounded-xl border border-token-border bg-canvas p-3 text-token-text backdrop:bg-black/80 sm:p-5"
    >
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold">Detail Lens</h2>
        <Button variant="secondary" onClick={close}>Close Lens</Button>
      </header>
      <p className="text-sm text-token-muted">
        Tap or drag on the full frame to inspect a fixed area. This local view enlarges image pixels
        without measuring distance or tracking the golfer.
      </p>
      {frame === 'error' && <p role="alert">Could not draw the video frame.</p>}
      {frame === 'waiting' && <p role="status">Waiting for a decoded frame…</p>}
      <div className={image ? 'grid items-center gap-3 sm:grid-cols-2' : 'hidden'}>
        <figure className="min-w-0 space-y-2">
          <figcaption className="text-sm font-medium">Full frame</figcaption>
          <div className="relative mx-auto w-fit max-w-full">
            <canvas
              ref={overview} aria-label="Full frame and crop window"
              className="block h-auto max-h-[32dvh] w-auto max-w-full touch-none cursor-crosshair sm:max-h-[50dvh]"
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
          <div className="relative mx-auto w-full max-w-[36dvh] overflow-hidden sm:max-w-[50dvh]">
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
    </dialog>
  );
}

function LensControl({ player, source }: Props) {
  const [video, setVideo] = useState<HTMLVideoElement | null>(null);
  return (
    <div className="px-4 py-2">
      <Button className="w-full" variant="secondary" onClick={() => setVideo(player.current)}>
        Detail Lens
      </Button>
      {video && <LensDialog video={video} source={source} close={() => setVideo(null)} />}
    </div>
  );
}

/** A new clip cannot inherit a dialog or pixel selection from a previous one. */
export function VideoLens(props: Props) {
  return <LensControl key={props.source} {...props} />;
}
