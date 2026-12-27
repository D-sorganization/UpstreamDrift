import { useEffect, useMemo, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import { clock, milliseconds, makeLanes, narrow, type Trial } from './series';
import { StripFigure } from './StripFigure';

interface Props {
  trial: Trial;
  selected: string[];
  colors: Record<string, string>;
  download?: BlobDownload;
}

function attempt<T>(compute: () => T) {
  try {
    return { value: compute(), error: null };
  } catch (e) {
    return { value: null, error: e instanceof Error ? e.message : 'Cannot plot this recording.' };
  }
}

function Review({ trial, selected, colors, download = saveBlob }: Props) {
  const [origin, setOrigin] = useState('');
  const [radius, setRadius] = useState(Infinity);
  const [shared, setShared] = useState(true);
  const [current, select] = useState(0);
  const [pin, hold] = useState(0);
  const chart = useRef<SVGSVGElement>(null);
  const data = useMemo(() => attempt(() => clock(trial)), [trial]);
  const marks = data.value?.marks;
  const anchor = marks?.find((m) => m.name === origin)?.index ?? 0;
  const scene = useMemo(
    () =>
      attempt(() => {
        if (!data.value) throw new Error(data.error);
        const w = narrow(data.value, anchor, radius);
        return { w, rows: makeLanes(trial, selected, w, shared) };
      }),
    [data, trial, selected, anchor, radius, shared],
  );
  const first = scene.value?.w.first ?? 0;
  const last = scene.value?.w.last ?? 0;
  const time = scene.value?.w.points[current - first]?.ms;
  function jump(index: number) {
    select(index);
    hold(index);
  }
  function save() {
    if (!chart.current) return;
    const svg = chart.current.cloneNode(true) as SVGSVGElement;
    svg.removeAttribute('class');
    const xml = new XMLSerializer().serializeToString(svg);
    download(new Blob([xml], { type: 'image/svg+xml;charset=utf-8' }), 'signal-strips.svg');
  }
  return (
    <>
      <div className="my-2 flex flex-wrap gap-2 text-xs">
        <label className="min-w-[8rem] flex-1">
          Time origin
          <Select
            className="mt-1 w-full"
            value={origin}
            aria-label="Time origin"
            onChange={(e) => {
              const name = e.target.value;
              setOrigin(name);
              jump(marks?.find((m) => m.name === name)?.index ?? 0);
            }}
          >
            <option value="">First sample</option>
            {marks
              ?.filter((m) => m.name)
              .map((m) => (
                <option value={m.name} key={m.name}>
                  {m.name}
                </option>
              ))}
          </Select>
        </label>
        <label className="min-w-[8rem] flex-1">
          Time window
          <Select
            className="mt-1 w-full"
            value={String(radius)}
            aria-label="Time window"
            onChange={(e) => {
              setRadius(Number(e.target.value));
              jump(anchor);
            }}
          >
            <option value="Infinity">Full record</option>
            {[100, 250, 500, 1000].map((v) => (
              <option key={v} value={v}>
                ±{v} ms
              </option>
            ))}
          </Select>
        </label>
        <label className="flex min-h-11 items-center gap-2 self-end">
          <input type="checkbox" checked={shared} onChange={(e) => setShared(e.target.checked)} />
          Same scale per unit
        </label>
      </div>
      {scene.value && time !== undefined ? (
        <>
          <div className="sticky top-0 z-10 mb-2 space-y-1 bg-surface py-1">
            <div className="flex flex-wrap items-center gap-1">
              <Button
                size="sm"
                variant="secondary"
                disabled={current === first}
                disabledReason="At first visible sample"
                onClick={() => select(current - 1)}
              >
                Previous sample
              </Button>
              <Button
                size="sm"
                variant="secondary"
                disabled={current === last}
                disabledReason="At last visible sample"
                onClick={() => select(current + 1)}
              >
                Next sample
              </Button>
              <Button size="sm" onClick={() => hold(current)}>
                Pin sample
              </Button>
              <Button size="sm" variant="secondary" onClick={save}>
                Save figure
              </Button>
            </div>
            <div className="flex items-center gap-3 text-xs tabular-nums">
              <input
                type="range"
                aria-label="Recorded sample"
                className="h-8 w-full min-w-0"
                aria-valuetext={milliseconds(time)}
                value={current}
                min={first}
                max={last}
                onChange={(e) => select(e.target.valueAsNumber)}
              />
              <span className="whitespace-nowrap">{milliseconds(time)}</span>
            </div>
          </div>
          <StripFigure
            chart={chart}
            colors={colors}
            trial={trial}
            current={current}
            pin={pin}
            select={select}
            zero={origin || 'First sample'}
            shared={shared}
            {...scene.value}
          />
          <p className="mt-3 text-xs text-token-muted">
            Drag along a row or use the slider to step through observations. The time axis follows
            the recorded clock. Each row fits the visible data. Lines break at missing values or
            intervals longer than three median steps ({milliseconds(scene.value.w.maxStep)}). The
            figure includes channel names, units, frames and definitions.
          </p>
        </>
      ) : (
        <p role="alert">{scene.error ?? 'Choose a recorded sample.'}</p>
      )}
    </>
  );
}

function Studio({ close, ...props }: Props & { close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current;
    el?.showModal();
    return () => el?.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      aria-label="Signal strips"
      onCancel={close}
      className="m-auto max-h-[95dvh] w-[min(96vw,70rem)] overflow-y-auto rounded-xl border border-token-border bg-surface p-3 text-sm text-token-text backdrop:bg-black/80 sm:p-5"
    >
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold">Signal strips</h2>
        <Button size="sm" variant="secondary" onClick={close}>
          Close strips
        </Button>
      </header>
      <Review {...props} />
    </dialog>
  );
}

export function SignalStrips(props: Props) {
  const [open, show] = useState(false);
  return (
    <>
      <Button
        aria-haspopup="dialog"
        disabled={!props.selected.length}
        disabledReason="Select a signal first"
        onClick={() => show(true)}
      >
        Signal strips
      </Button>
      {open && <Studio {...props} close={() => show(false)} />}
    </>
  );
}
