import { EndpointTiming } from './EndpointTiming';
import { useMemo, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { title, type Clip } from '../traceSamples';
import { importGolfer } from '../referenceGroup/distribution';
import { PairPlot, PairReading } from './PairPlot';
import { pairedChanges } from './paired';

type Trial = { name: string; clip: Clip };
type Event = [string, number];

function Session({ example, events }: { example: Clip; events: Event[] }) {
  const controls = useRef<HTMLInputElement>(null);
  const starts = events.filter(([, i]) => i < events[events.length - 1][1]);
  const [from, setFrom] = useState(starts.find(([k]) => k === 'top')?.[0] ?? starts[0][0]);
  const ends = events.filter(([, i]) => i > example.events.get(from)!);
  const [to, setTo] = useState(ends.find(([k]) => k === 'impact')?.[0] ?? ends[ends.length - 1][0]);
  const [channel, setChannel] = useState([...example.channels.keys()][0]);
  const [trials, setTrials] = useState<Trial[]>([]);
  const [selected, setSelected] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [verified, verify] = useState(false);
  const data = useMemo(
    () =>
      pairedChanges(
        example,
        trials.map((t) => t.clip),
        channel,
        from,
        to,
      ),
    [example, trials, channel, from, to],
  );
  const metric = example.channels.get(channel)!;

  async function replace(files: File[]) {
    setError('');
    setBusy(true);
    verify(false);
    setSelected(0);
    setTrials([]);
    try {
      const { clips } = await importGolfer(example, [], files);
      setTrials(clips.map((clip, i) => ({ clip, name: files[i].name })));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not read the selected trials.');
    } finally {
      setBusy(false);
      requestAnimationFrame(() => {
        if (document.activeElement === document.body)
          controls.current?.focus({ preventScroll: true });
      });
    }
  }

  return (
    <section aria-label="Paired Changes" className="mt-2 min-w-0 space-y-3">
      <p>
        Choose repeated swings from one session. Each selection replaces the batch. Only the
        Reference Clip is used as an example. Closing this tool clears the batch.
      </p>
      <label className="block">
        Session Swings
        <input
          ref={controls}
          type="file"
          multiple
          accept=".json,application/json"
          disabled={busy}
          className="block min-h-11 w-full min-w-0 text-xs file:min-h-11"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = '';
            if (files.length) void replace(files);
          }}
        />
      </label>
      <p className="text-xs">
        Local GolfMetrics JSON · 16 MiB per file · 60 swings and 32 MiB total
      </p>
      {busy && <p role="status">Reading swings…</p>}
      {error && <p role="alert">{error}</p>}
      <div className="grid gap-2 sm:grid-cols-3">
        <label className="min-w-0">
          Paired Measurement
          <Select
            className="block w-full"
            value={channel}
            onChange={(e) => {
              setChannel(e.target.value);
              verify(false);
            }}
          >
            {[...example.channels].map(([key, m]) => (
              <option key={key} value={key}>
                {m.label}
              </option>
            ))}
          </Select>
        </label>
        <label className="min-w-0">
          Start Event
          <Select
            className="block w-full"
            value={from}
            onChange={(e) => {
              const key = e.target.value;
              setFrom(key);
              if (example.events.get(to)! <= example.events.get(key)!)
                setTo(events[events.length - 1][0]);
              verify(false);
            }}
          >
            {starts.map(([key]) => (
              <option key={key} value={key}>
                {title(key)}
              </option>
            ))}
          </Select>
        </label>
        <label className="min-w-0">
          End Event
          <Select
            className="block w-full"
            value={to}
            onChange={(e) => {
              setTo(e.target.value);
              verify(false);
            }}
          >
            {ends.map(([key]) => (
              <option key={key} value={key}>
                {title(key)}
              </option>
            ))}
          </Select>
        </label>
      </div>
      <p>
        {metric.definition} · {metric.frame} · {metric.unit === '1' ? 'Unitless' : metric.unit}
      </p>
      <p>
        Reference · {example.source} ({example.calibration})
      </p>
      {trials.length > 0 && (
        <>
          <p className="font-semibold" role="status">
            {data.count} of {trials.length} complete pairs
          </p>
          <details>
            <summary className="min-h-11 cursor-pointer">Check Recordings and Exclusions</summary>
            <p>Sample indices start at zero. Angular changes over half a turn are excluded.</p>
            <ol className="space-y-2">
              {trials.map(({ name, clip }, i) => (
                <li key={i} className="border-t border-token-border pt-2">
                  <p>
                    {name} · {clip.source} ({clip.calibration})
                  </p>
                  <PairReading label={`Trial ${i + 1}`} row={data.rows[i]} unit={metric.unit} />
                </li>
              ))}
            </ol>
          </details>
          <label className="flex min-h-11 items-center gap-2">
            <input type="checkbox" checked={verified} onChange={(e) => verify(e.target.checked)} />I
            checked the session, clubs, handedness, calibration and both events. This measurement
            uses the same linear scale without angle wrapping.
          </label>
          {verified && (
            <>
              <label className="block">
                Inspect Swing
                <Select
                  className="block w-full"
                  value={selected}
                  onChange={(e) => setSelected(Number(e.target.value))}
                >
                  {trials.map(({ name }, i) => (
                    <option key={i} value={i}>
                      {i + 1} · {name}
                    </option>
                  ))}
                </Select>
              </label>
              <PairPlot
                data={data}
                selected={selected}
                unit={metric.unit}
                start={title(from)}
                end={title(to)}
              />
              <p className="text-xs">
                Change is end minus start in each file. Each complete session pair counts once. The
                single reference is separate. Changes do not grade performance.
              </p>
              <EndpointTiming
                example={example}
                trials={trials}
                channel={channel}
                from={from}
                to={to}
                selected={selected}
                onSelect={setSelected}
              />
            </>
          )}
        </>
      )}
    </section>
  );
}

export function SessionReview({ example }: { example: Clip }) {
  const [open, setOpen] = useState(false);
  const events = [...example.events].sort((a, b) => a[1] - b[1]);
  if (!example.channels.size || events.length < 2 || events[0][1] === events[events.length - 1][1])
    return null;
  return (
    <div>
      <Button variant="secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        Compare Paired Changes
      </Button>
      {open && <Session example={example} events={events} />}
    </div>
  );
}
