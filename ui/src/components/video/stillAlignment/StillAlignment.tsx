import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { align } from './alignment';
import { FrameCard } from './FrameCard';
import type { Still } from './LandmarkPicker';

function Overlay({ a, b }: { a: Still; b: Still }) {
  const [opacity, blend] = useState(50);
  const [guide, show] = useState(true);
  const fit = align(a.marks, b.marks);
  const check = a.marks[2];
  if (!fit || !check) return null;
  const { width, height } = a;
  const { u, v, x, y, mapped } = fit;
  const outside = mapped.x < 0 || mapped.x > width || mapped.y < 0 || mapped.y > height;
  const r = Math.max(width, height) / 85;
  return (
    <section
      aria-label="Overlay"
      className="space-y-3 rounded-lg border border-token-border bg-surface p-3"
    >
      <div className="flex flex-wrap justify-between gap-2">
        <h3 className="font-semibold">Independent Check</h3>
        <span className="tabular-nums">
          B to A · {fit.scale.toFixed(3)}× · {Math.abs(fit.degrees).toFixed(1)}°{' '}
          {Math.abs(fit.degrees) >= 0.05 && (fit.degrees > 0 ? 'clockwise' : 'counterclockwise')}
        </span>
      </div>
      <svg
        role="img"
        aria-label="Aligned stills with B over A"
        viewBox={'0 0 ' + width + ' ' + height}
        style={{ maxWidth: (62 * width) / height + 'dvh' }}
        className="mx-auto block w-full overflow-hidden rounded bg-black"
      >
        <image href={a.url} width={width} height={height} />
        <image
          href={b.url}
          width={b.width}
          height={b.height}
          opacity={opacity / 100}
          transform={'matrix(' + [u, v, -v, u, x, y].join(' ') + ')'}
        />
        {guide && (
          <g fill="none" strokeWidth={r / 3}>
            {['black', 'white'].map((color, i) => (
              <g key={color} stroke={color} strokeWidth={r / (i ? 4 : 2)}>
                <line x1={check.x} y1={check.y} x2={mapped.x} y2={mapped.y} />
                <circle cx={check.x} cy={check.y} r={r} />
                <rect x={mapped.x - r} y={mapped.y - r} width={2 * r} height={2 * r} />
              </g>
            ))}
          </g>
        )}
      </svg>
      <div className="flex flex-wrap items-center gap-x-4">
        <label className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
          <span className="tabular-nums">B Opacity · {opacity}%</span>
          <input
            type="range"
            aria-label="B Opacity"
            className="min-w-24 flex-1"
            min={0}
            max={100}
            value={opacity}
            onChange={(event) => blend(Number(event.target.value))}
          />
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={guide} onChange={(event) => show(event.target.checked)} />
          Check Marks
        </label>
      </div>
      <p role="status" className="font-medium tabular-nums">
        Circle A to square B · {fit.error.toFixed(1)} px · {(fit.fraction * 100).toFixed(1)}% of A’s
        anchor span
      </p>
      {outside && <p>The B check lies outside A’s crop.</p>}
      <p className="text-sm text-token-muted">
        A remains visible beyond the edges of B. The third pair stays out of the fit. The gap uses
        pixels in still A. Camera position, perspective, timing and mark placement can all change
        it. This view cannot measure a physical distance or joint angle.
      </p>
    </section>
  );
}

export function StillAlignment({ onDismiss }: { onDismiss: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [a, setA] = useState<Still | null>(null);
  const [b, setB] = useState<Still | null>(null);
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);

  function dismiss() {
    dialog.current?.close();
    onDismiss();
  }

  return (
    <dialog
      ref={dialog}
      aria-label="Align Swing Stills"
      onCancel={(event) => {
        if (event.target !== event.currentTarget) return;
        event.preventDefault();
        dismiss();
      }}
      className="m-auto max-h-[94dvh] w-[96vw] max-w-5xl overflow-y-auto rounded-xl bg-canvas text-token-text backdrop:bg-black/75"
    >
      <div className="sticky top-0 z-10 flex items-center justify-between gap-2 border-b border-token-border bg-canvas p-3">
        <h2 className="text-lg font-semibold">Align Swing Stills</h2>
        <Button variant="secondary" onClick={dismiss}>
          Close
        </Button>
      </div>
      <div className="space-y-4 p-3 text-sm sm:p-5">
        <p>
          Choose two videos from similar camera angles. Pin the same swing event in each. Mark two
          widely spaced points in the same order, then check a third point. For example, align the
          heels and check the hands.
        </p>
        <p className="text-token-muted">
          Tap the picture or use arrows and Enter. Shift moves one pixel. Select a mark to correct
          it. Both clips stay local. Closing clears this comparison.
        </p>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <FrameCard side="A" still={a} onUpdate={setA} />
          <FrameCard side="B" still={b} onUpdate={setB} />
        </div>
        {a && b && <Overlay a={a} b={b} />}
      </div>
    </dialog>
  );
}
