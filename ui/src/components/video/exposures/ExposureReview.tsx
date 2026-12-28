import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { decode, plan, type Exposure, type Mode, MAX_EXPOSURES } from './exposure';
import { ExposureResult } from './ExposureResult';

type Props = { source: string; duration: number; end: number; onDismiss: () => void };

const spacings = [5, 10, 20, 40, 80, 100, 200];
const minimum = spacings[0];

function Sequence({
  source,
  duration,
  end,
  count,
  step,
  children,
}: Omit<Props, 'onDismiss'> & {
  count: number;
  step: number;
  children: (rows: Exposure[]) => ReactNode;
}) {
  const [rows, setRows] = useState<Exposure[]>([]);
  const [error, setError] = useState('');
  useEffect(() => {
    const stop = new AbortController();
    async function run() {
      try {
        const times = plan(duration, end, step, count);
        const result = await decode(source, times, stop.signal);
        if (!stop.signal.aborted) setRows(result);
      } catch (e) {
        if (!stop.signal.aborted)
          setError(e instanceof Error ? e.message : 'Cannot prepare exposures.');
      }
    }
    void run();
    return () => stop.abort();
  }, [source, duration, end, count, step]);
  if (error) return <p role="alert">{error}</p>;
  if (!rows.length) return <p role="status">Preparing local pictures…</p>;
  return children(rows);
}

export function ExposureReview({ source, duration, end: initial, onDismiss }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const last = Math.ceil(duration * 1000) - 1;
  const defaultCount = Math.min(5, Math.floor(last / minimum) + 1);
  const defaultStep =
    spacings.filter((n) => n <= 40 && n * (defaultCount - 1) <= last).pop() ?? minimum;
  const span = defaultStep * (defaultCount - 1);
  const [end, setEnd] = useState(String(Math.max(span, Math.min(last, initial))));
  const [step, space] = useState(defaultStep);
  const [count, setCount] = useState(defaultCount);
  const [mode, setMode] = useState<Mode>('blend');
  const [history, setHistory] = useState(60);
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
      aria-label="Swing Exposures"
      onCancel={(event) => {
        event.preventDefault();
        dismiss();
      }}
      className="m-auto max-h-[94dvh] w-[96vw] max-w-4xl overflow-auto rounded-xl bg-canvas text-token-text backdrop:bg-black/75"
    >
      <header className="sticky top-0 z-10 flex items-center justify-between gap-2 border-b border-token-border bg-canvas p-3">
        <h2 className="text-lg font-semibold">Swing Exposures</h2>
        <Button variant="secondary" onClick={dismiss}>
          Close
        </Button>
      </header>
      <div className="space-y-3 p-3 text-sm sm:p-5">
        {last < minimum ? (
          <p role="alert">Choose a clip longer than {minimum} ms.</p>
        ) : (
          <>
            {initial < span && (
              <p>Started at the first complete interval because the playhead was too early.</p>
            )}
            <p>
              Use a fixed camera. Choose an end up to {last} ms. Select a picture below to inspect
              it on its own.
            </p>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              <label className="col-span-2 flex min-w-0 flex-col gap-1 sm:col-span-1">
                End Time (ms)
                <input
                  type="number"
                  className="min-h-11 rounded border border-token-border p-2"
                  min={0}
                  max={last}
                  value={end}
                  onChange={(event) => setEnd(event.target.value)}
                />
              </label>
              <label className="flex min-w-0 flex-col gap-1">
                Exposure Count
                <Select value={count} onChange={(event) => setCount(Number(event.target.value))}>
                  {Array.from({ length: MAX_EXPOSURES - 1 }, (_, i) => i + 2).map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </Select>
              </label>
              <label className="flex min-w-0 flex-col gap-1">
                Spacing
                <Select value={step} onChange={(event) => space(Number(event.target.value))}>
                  {spacings.map((n) => (
                    <option key={n} value={n}>
                      {n} ms
                    </option>
                  ))}
                </Select>
              </label>
            </div>
            <Sequence
              key={JSON.stringify([source, duration, end, count, step])}
              source={source}
              duration={duration}
              end={end === '' ? NaN : Number(end)}
              count={count}
              step={step}
            >
              {(rows) => (
                <ExposureResult
                  rows={rows}
                  mode={mode}
                  setMode={setMode}
                  history={history}
                  setHistory={setHistory}
                />
              )}
            </Sequence>
          </>
        )}
      </div>
    </dialog>
  );
}
