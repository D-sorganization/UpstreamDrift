import { useEffect, useMemo, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { Clip } from '../traceSamples';
import { distribution, importGolfer, reading, suffix, type Golfer } from './distribution';
import { EventStrip } from './EventStrip';

const title = (key: string) =>
  key.replace(/_/g, ' ').replace(/\b[a-z]/g, (letter) => letter.toUpperCase());

function Study({ player }: { player: Clip }) {
  const events = [...player.events.keys()];
  const keys = [...player.channels.keys()];
  const [event, setEvent] = useState(events.includes('impact') ? 'impact' : events[0]);
  const [channel, setChannel] = useState(keys[0]);
  const [groups, setGroups] = useState<Golfer[]>([]);
  const [verified, verify] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const result = useMemo(
    () => distribution(player, groups, event, channel),
    [player, groups, event, channel],
  );
  const total = groups.reduce((n, g) => n + g.clips.length, 0);
  const metric = player.channels.get(channel)!;

  // A disabled picker and a removed button both drop keyboard focus.
  const picker = useRef<HTMLInputElement>(null);
  const settled = useRef(false);
  useEffect(() => {
    if (settled.current && !busy && document.activeElement === document.body)
      picker.current?.focus({ preventScroll: true });
    settled.current = true;
  }, [busy, groups]);

  async function add(files: File[]) {
    setError('');
    setBusy(true);
    verify(false);
    try {
      const batch = await importGolfer(player, groups, files);
      const id = (groups[groups.length - 1]?.id ?? 0) + 1;
      setGroups([...groups, { ...batch, id }]);
    } catch (cause) {
      setError(cause instanceof RangeError || cause instanceof TypeError
        ? cause.message : 'Could not read this batch. Check the selected JSON files.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-label="Group Comparison" className="mt-2 min-w-0 space-y-3">
      <p>Use the Player Clip as the subject. Select one reference golfer’s swings
        together, then add the next golfer. The separate Reference Clip is excluded.
        Closing this panel or replacing the Player Clip clears the group.</p>
      <label className="block">
        Add One Golfer
        <input ref={picker} type="file" multiple accept=".json,application/json" disabled={busy}
          className="block min-h-11 w-full min-w-0 text-xs file:min-h-11"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = '';
            if (files.length) void add(files);
          }} />
      </label>
      <p className="text-xs">Local GolfMetrics JSON · 16 MiB per file · 60 swings and 32 MiB total</p>
      {busy && <p role="status">Reading Swings…</p>}
      {error && <p role="alert">{error}</p>}
      <div className="grid gap-2 sm:grid-cols-2">
        <label className="min-w-0">
          Group Event
          <Select className="block w-full" value={event}
            onChange={(e) => { setEvent(e.target.value); verify(false); }}>
            {events.map((key) => <option key={key} value={key}>{title(key)}</option>)}
          </Select>
        </label>
        <label className="min-w-0">
          Group Measurement
          <Select className="block w-full" value={channel}
            onChange={(e) => { setChannel(e.target.value); verify(false); }}>
            {keys.map((key) => <option key={key} value={key}>{player.channels.get(key)?.label}</option>)}
          </Select>
        </label>
      </div>
      <p>{metric.definition} · {metric.frame} · {metric.unit === '1' ? 'Unitless' : metric.unit}</p>
      <p>Player · {player.source} ({player.calibration})</p>
      <p className="font-semibold">
        {result.contributors} {result.contributors === 1 ? 'golfer' : 'golfers'} · {result.used} of {total} swings
      </p>
      <label className="flex min-h-11 items-center gap-2">
        <input type="checkbox" checked={verified} disabled={busy || !total}
          onChange={(e) => verify(e.target.checked)} />
        I verified the golfers, clubs, handedness, event, calibration and measurement
        definitions. The values use a linear scale without angle wrapping.
      </label>
      {result.wide && <p role="alert">These angles span more than half a turn. Values that
        wrap at ±180° give a wrong median here. Check the readings below first.</p>}
      {verified && <EventStrip result={result} unit={metric.unit} />}
      {result.rows.map(({ id, values, value, count }, index) => (
        <div key={id} className="flex flex-wrap items-start justify-between gap-2 border-t border-token-border pt-2">
          <details className="min-w-0 flex-1 basis-48">
            <summary className="min-h-11 cursor-pointer">
              Golfer {id} · {count}/{values.length} · {value === null ? 'No reading' : reading(value, metric.unit)}
            </summary>
            <ol className="list-inside list-decimal">
              {values.map((entry, i) => {
                const clip = groups[index].clips[i];
                return (
                  <li key={i}>
                    {clip.source} ({clip.calibration}) · {entry.reason || String(entry.value) + suffix(metric.unit)}
                  </li>
                );
              })}
            </ol>
          </details>
          <Button variant="secondary" disabled={busy} onClick={() => {
            setGroups(groups.filter((g) => g.id !== id));
            verify(false);
          }}>Remove Golfer {id}</Button>
        </div>
      ))}
    </section>
  );
}

export function ReferenceGroup({ player }: { player: Clip }) {
  const [open, setOpen] = useState(false);
  if (!player.channels.size || !player.events.size) return null;
  return (
    <div>
      <Button variant="secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        Reference Group
      </Button>
      {open && <Study player={player} />}
    </div>
  );
}
