import { useLayoutEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { columnAt, paint, rows, type Strip } from './strip';

const time = (seconds: number) => Number((seconds * 1000).toFixed(3)) + ' ms';
type Props = { strip: Strip; seek: (seconds: number) => void; clear: () => void };

export function StripView({ strip, seek, clear }: Props) {
  const { frames, positions, width, missed } = strip;
  const [changes, compare] = useState(false);
  const [index, select] = useState(0);
  const [expanded, expand] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const slider = useRef<HTMLInputElement>(null);
  function close() {
    dialog.current?.close();
    expand(false);
  }
  const canvas = useRef<HTMLCanvasElement>(null);
  const here = frames[index];
  useLayoutEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    const image = ctx.createImageData(width, rows);
    image.data.set(paint(strip, changes));
    ctx.putImageData(image, 0, 0);
  }, [changes, strip, width, expanded]);
  const selected = 'Picture ' + (index + 1) + ' of ' + frames.length + ' · ' + time(here.seconds);
  const review = (
    <div className="space-y-2 tabular-nums">
      <p>
        {frames.length} pictures · {missed} missed presentation{missed === 1 ? '' : 's'}
      </p>
      {strip.unverified > 0 && (
        <p className="text-xs">
          Skipped {strip.unverified} callback{strip.unverified === 1 ? '' : 's'} due to timing.
          Skips between retained pictures also count toward missed presentations.
        </p>
      )}
      <p className="text-xs">
        Read left to right in capture order. Each column runs from the first point at the top to the
        second at the bottom. A marked break can cover several presentations. Width does not measure
        elapsed time.
      </p>
      <label className="flex min-h-11 items-center gap-2">
        <input type="checkbox" checked={changes} onChange={(e) => compare(e.target.checked)} />
        Change From First
      </label>
      {changes && (
        <p className="text-xs">
          Brighter colors show larger absolute changes in each color channel from the first picture.
        </p>
      )}
      <button
        type="button"
        className="relative block w-full cursor-crosshair overflow-hidden rounded bg-canvas"
        aria-label="Inspect a strip column or use the picture slider"
        onClick={(e) => {
          if (!e.detail) {
            slider.current?.focus();
            return;
          }
          const box = e.currentTarget.getBoundingClientRect();
          if (box.width > 0) select(columnAt(strip, (e.clientX - box.left) / box.width));
        }}
      >
        <canvas
          ref={canvas}
          aria-hidden="true"
          width={width}
          height={rows}
          className={expanded ? 'block h-[34dvh] min-h-36 w-full' : 'block h-36 w-full'}
          style={{ imageRendering: 'pixelated' }}
        />
        {positions.map((p, i) =>
          i > 0 && p > positions[i - 1] + 1 ? (
            <span
              key={p}
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 border-l-2 border-dashed border-warning"
              style={{ left: ((p - 0.5) * 100) / width + '%' }}
            />
          ) : null,
        )}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white ring-1 ring-black"
          style={{ left: ((positions[index] + 0.5) * 100) / width + '%' }}
        />
      </button>
      <label className="block">
        <span>{selected}</span>
        <input
          ref={slider}
          type="range"
          className="block min-h-11 w-full"
          aria-label="Captured Picture"
          aria-valuetext={selected}
          min={0}
          max={frames.length - 1}
          value={index}
          onChange={(e) => select(e.target.valueAsNumber)}
        />
      </label>
      <p className="text-xs">
        {index > 0
          ? 'From previous · ' +
            time(here.seconds - frames[index - 1].seconds) +
            ' · ' +
            (here.presented - frames[index - 1].presented - 1) +
            ' missed'
          : 'First captured picture'}
      </p>
      <div className="flex flex-wrap gap-2">
        <Button
          className="max-w-full"
          onClick={() => {
            if (expanded) close();
            seek(here.seconds);
          }}
        >
          Show Picture
        </Button>
        <Button
          className="max-w-full"
          variant="secondary"
          onClick={() => {
            if (expanded) close();
            clear();
          }}
        >
          Clear Strip
        </Button>
      </div>
      <p className="text-xs">
        The player seeks to a presentation timestamp. Check the returned frame. A browser can skip
        or repeat pictures.
      </p>
    </div>
  );
  return (
    <>
      <Button
        variant="secondary"
        className="max-w-full"
        onClick={() => {
          dialog.current?.showModal();
          expand(true);
        }}
      >
        Expand Strip
      </Button>
      {!expanded && review}
      <dialog
        ref={dialog}
        aria-label="Line Motion"
        className="m-auto max-h-[94dvh] w-[96vw] max-w-5xl overflow-auto rounded-xl bg-canvas p-4 text-sm text-token-text backdrop:bg-black/75"
        onCancel={(e) => {
          e.preventDefault();
          close();
        }}
      >
        <div className="mb-3 flex items-center justify-between gap-2">
          <h2 className="text-lg font-semibold">Line Motion</h2>
          <Button variant="secondary" onClick={close}>
            Close
          </Button>
        </div>
        {expanded && review}
      </dialog>
    </>
  );
}
