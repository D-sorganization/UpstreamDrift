import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { ClipPicker } from '../traceReview/ClipPicker';
import type { Clip } from '../traceReview/traceSamples';
import { exclude, readAttempts, STEPS, TOLERANCES, type Attempt } from './measurements';
import { TrialGrid } from './TrialGrid';

function Controls({ reference, attempts }: { reference: Clip; attempts: Attempt[] }) {
  const channels = [...reference.channels.keys()];
  const events = [...reference.events.keys()];
  const [event, setEvent] = useState(events.includes('impact') ? 'impact' : events[0]);
  const [channel, setChannel] = useState(channels[0]);
  const [step, setStep] = useState(STEPS[0]);
  const [tolerance, setTolerance] = useState(5);
  const [verified, authorize] = useState(false);
  const trace = reference.channels.get(channel)!;
  const field = 'flex min-w-0 flex-col gap-1';
  const settings = { event, channel, step, tolerance };
  return (
    <>
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <label className={field}>
          Measurement
          <Select
            value={channel}
            onChange={(e) => {
              setChannel(e.target.value);
              authorize(false);
            }}
          >
            {channels.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </Select>
        </label>
        <label className={field}>
          Map Event
          <Select
            value={event}
            onChange={(e) => {
              setEvent(e.target.value);
              authorize(false);
            }}
          >
            {events.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </Select>
        </label>
        <label className={field}>
          Column Spacing
          <Select value={step} onChange={(e) => setStep(Number(e.target.value))}>
            {STEPS.map((n) => (
              <option key={n} value={n}>
                {n} ms
              </option>
            ))}
          </Select>
        </label>
        <label className={field}>
          Timing Tolerance
          <Select value={tolerance} onChange={(e) => setTolerance(Number(e.target.value))}>
            {TOLERANCES.map((n) => (
              <option key={n} value={n}>
                {n === 0 ? 'Exact' : n + ' ms'}
              </option>
            ))}
          </Select>
        </label>
      </div>
      <p>
        {trace.definition} · {trace.unit === '1' ? '' : trace.unit + ' · '}
        {trace.frame} · {reference.world} ·{' '}
        {reference.convention}
      </p>
      <p className="text-xs text-token-muted">
        Both samples must be within tolerance of the column time and of each other. Each attempt
        gets a row in selection order.
      </p>
      <ol
        className="max-h-36 overflow-auto rounded bg-surface p-2 text-xs"
        tabIndex={0}
        aria-label="Sources and Exclusions"
      >
        <li>
          Reference · {reference.source} · {reference.calibration}
        </li>
        {attempts.map((attempt, i) => (
          <li key={i}>
            {i + 1} ·{' '}
            {attempt.clip && (
              <>
                {attempt.clip.source} · {attempt.clip.calibration}{' '}
              </>
            )}
            {exclude(reference, attempt, settings)}
          </li>
        ))}
      </ol>
      <label className="flex items-start gap-2">
        <input type="checkbox" checked={verified} onChange={(e) => authorize(e.target.checked)} />I
        reviewed the club, side, event and calibration. I will treat unverified comparisons as
        exploratory and use a linear scale without angle wrapping.
      </label>
      {verified && <TrialGrid reference={reference} attempts={attempts} settings={settings} />}
    </>
  );
}

function Attempts({ reference }: { reference: Clip }) {
  const [rows, setRows] = useState<Attempt[]>([]);
  const [error, setError] = useState('');
  const [reading, busy] = useState(false);
  const ticket = useRef(0);
  useEffect(
    () => () => {
      ticket.current++;
    },
    [],
  );
  async function load(files: File[]) {
    const id = ++ticket.current;
    setRows([]);
    setError('');
    busy(true);
    try {
      const result = await readAttempts(files);
      if (ticket.current === id) setRows(result);
    } catch (err) {
      if (ticket.current === id)
        setError(err instanceof Error ? err.message : 'Cannot read attempts');
    } finally {
      if (ticket.current === id) busy(false);
    }
  }
  if (!reference.channels.size || !reference.events.size)
    return <p role="alert">Choose a reference with a scalar channel and a named event.</p>;
  return (
    <>
      <label className="block">
        Session Attempts
        <input
          type="file"
          multiple
          accept=".json,application/json"
          className="block w-full text-xs file:min-h-11"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            if (files.length) void load(files);
          }}
        />
      </label>
      {reading && <p role="status">Reading local files…</p>}
      {error && <p role="alert">{error}</p>}
      {!!rows.length && <Controls key={ticket.current} reference={reference} attempts={rows} />}
    </>
  );
}

function Review() {
  const [reference, setReference] = useState<Clip | null>(null);
  return (
    <div className="mt-3 space-y-3">
      <p>
        Compare up to 30 GolfMetrics files with one separate reference. A single example cannot
        establish a professional range. Files stay local. Close Session Map to clear them.
      </p>
      <ClipPicker label="Map Reference" onLoad={setReference} />
      {reference && <Attempts reference={reference} />}
    </div>
  );
}

export function SessionMap() {
  const [open, toggle] = useState(false);
  return (
    <section className="min-w-0 rounded-lg border border-token-border p-3 text-sm wrap-anywhere">
      <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>
        Session Map
      </Button>
      {open && <Review />}
    </section>
  );
}
