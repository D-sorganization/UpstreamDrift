import { useMemo, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { Clip } from '../traceSamples';
import { buildTracks, pathOptions } from './paths';
import { Replay } from './Replay';

interface Pair {
  a: Clip;
  b: Clip;
  events: string[];
}
function Panel({ a, b, events, keys }: { keys: string[] } & Pair) {
  const [key, select] = useState(keys[0]);
  const [event, choose] = useState(events.includes('impact') ? 'impact' : events[0]);
  const [span, setSpan] = useState(250);
  const result = useMemo(() => {
    try {
      return { tracks: buildTracks(a, b, key, event, span) };
    } catch (error) {
      if (error instanceof RangeError) return { error: error.message };
      throw error;
    }
  }, [a, b, key, event, span]);
  const channel = a.paths!.get(key)!;
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2">
        <label className="min-w-0 flex-auto">
          Point
          <Select className="block w-full" value={key} onChange={(e) => select(e.target.value)}>
            {keys.map((k) => (
              <option key={k} value={k}>
                {a.paths!.get(k)!.label} · {k}
              </option>
            ))}
          </Select>
        </label>
        <label className="min-w-0 flex-auto">
          Path event
          <Select className="block w-full" value={event} onChange={(e) => choose(e.target.value)}>
            {events.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </Select>
        </label>
        <label>
          Path window
          <Select className="block" value={span} onChange={(e) => setSpan(Number(e.target.value))}>
            {[50, 100, 250, 500, 1000, 2000].map((n) => (
              <option key={n} value={n}>
                ±{n} ms
              </option>
            ))}
          </Select>
        </label>
      </div>
      <p>
        {channel.definition} · {a.world} · {a.convention}
      </p>
      <p>
        Positions are relative to each clip’s own event point. Axes keep their recorded directions.
        Check calibration, handedness and event definitions.
      </p>
      {result.tracks ? (
        <Replay
          key={JSON.stringify([key, event, span])}
          tracks={result.tracks}
          sources={[a, b].map((c) => c.source + ' · ' + c.calibration)}
        />
      ) : (
        <p role="alert">{result.error}</p>
      )}
    </div>
  );
}

export function PathReview({ a, b, events }: Pair) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, show] = useState(false);
  const keys = useMemo(() => pathOptions(a, b), [a, b]);
  if (!a.paths?.size && !b.paths?.size) return null;
  if (!keys.length)
    return (
      <p>
        No matching world position in metres. Check the point, definition, frame and convention.
      </p>
    );
  return (
    <>
      <Button
        variant="secondary"
        aria-haspopup="dialog"
        onClick={() => {
          dialog.current?.showModal();
          show(true);
        }}
      >
        Compare Paths
      </Button>
      <dialog
        ref={dialog}
        aria-label="Compare paths"
        onClose={() => show(false)}
        className="m-auto max-h-[95dvh] w-[96vw] max-w-5xl overflow-auto rounded-xl bg-canvas p-3 text-sm text-token-text wrap-anywhere backdrop:bg-black/75"
      >
        <div className="mb-2 flex items-center justify-between gap-2">
          <h2 className="text-lg font-semibold">Event-relative paths</h2>
          <Button variant="secondary" onClick={() => dialog.current?.close()}>
            Close
          </Button>
        </div>
        {open && <Panel a={a} b={b} keys={keys} events={events} />}
      </dialog>
    </>
  );
}
