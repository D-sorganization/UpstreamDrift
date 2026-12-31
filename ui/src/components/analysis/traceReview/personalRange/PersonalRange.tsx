import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { saveBlob } from '@/utils/saveBlob';
import type { Clip } from '../traceSamples';
import {
  encodePlan,
  makePlan,
  readPlan,
  maxBytes,
  maxCue,
  parseLimit,
  radii,
  type Plan,
} from './range';
import { RangeChart } from './RangeChart';

const field = 'flex min-w-0 flex-col gap-1';
const input = 'min-h-11 min-w-0 rounded border border-token-border bg-canvas p-2';

function initial(clip: Clip) {
  return {
    channel: [...clip.channels.keys()][0],
    event: [...clip.events.keys()][0],
    lower: '',
    upper: '',
    cue: '',
    radius: 1,
  };
}
type Draft = ReturnType<typeof initial>;

function message(error: unknown) {
  return error instanceof Error && !(error instanceof SyntaxError)
    ? error.message
    : 'Select a valid personal range JSON file.';
}

export function PersonalRange({ clip }: { clip: Clip }) {
  const [draft, update] = useState(() => initial(clip));
  const [plan, show] = useState<Plan | null>(null);
  const [error, fail] = useState('');
  const [note, notify] = useState('');
  const ticket = useRef(0);
  useEffect(
    () => () => {
      ticket.current++;
    },
    [],
  );
  const trace = clip.channels.get(draft.channel);
  if (!trace || !draft.event)
    return <p>A personal range needs a player event and a scalar measurement.</p>;

  function edit(patch: Partial<Draft>) {
    ticket.current++;
    update((current) => ({ ...current, ...patch }));
    show(null);
    fail('');
    notify('');
  }
  function check() {
    ticket.current++;
    fail('');
    notify('');
    try {
      const next = makePlan(clip, {
        ...draft,
        lower: parseLimit(draft.lower),
        upper: parseLimit(draft.upper),
      });
      show(next);
    } catch (e) {
      show(null);
      fail(message(e));
    }
  }
  function save() {
    if (!plan) return;
    try {
      saveBlob(new Blob([encodePlan(plan)], { type: 'application/json' }), 'personal-range.json');
    } catch (e) {
      fail(message(e));
    }
  }
  async function load(file: File) {
    edit(initial(clip));
    const run = ticket.current;
    notify('Reading plan…');
    try {
      if (file.size > maxBytes) throw new RangeError('Choose a plan up to 32 KiB.');
      const text = await file.text();
      if (run !== ticket.current) return;
      const { channel, event, radius, cue, lower, upper } = readPlan(clip, text);
      update({ channel, event, radius, cue, lower: String(lower), upper: String(upper) });
      notify('Plan loaded. Review the settings before checking this player.');
    } catch (e) {
      if (run === ticket.current) {
        fail(message(e));
        notify('');
      }
    }
  }
  return (
    <details className="-mx-3 rounded-lg border border-token-border p-2 sm:mx-0 sm:p-3">
      <summary className="cursor-pointer font-semibold">Personal Event Range</summary>
      <div className="mt-3 space-y-3">
        <p>
          Use a linear measurement from the player clip. Set both limits with the player. Leave out
          wrapped angles. Verify the event, club, side and calibration.
        </p>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className={field}>
            Player Measurement
            <Select
              value={draft.channel}
              onChange={(e) => edit({ channel: e.target.value, lower: '', upper: '', cue: '' })}
            >
              {[...clip.channels].map(([key, t]) => (
                <option key={key} value={key}>
                  {t.label} · {key}
                </option>
              ))}
            </Select>
          </label>
          <label className={field}>
            Player Event
            <Select
              value={draft.event}
              onChange={(e) => edit({ event: e.target.value, lower: '', upper: '', cue: '' })}
            >
              {[...clip.events.keys()].map((key) => (
                <option key={key}>{key}</option>
              ))}
            </Select>
          </label>
        </div>
        <p className="text-xs text-token-muted">
          {trace.definition} · {trace.unit} · {trace.frame}
          <br />
          {clip.world} · {clip.convention} · Calibration {clip.calibration}
        </p>
        <div className="grid gap-3 sm:grid-cols-3">
          {(['lower', 'upper'] as const).map((key) => (
            <label key={key} className={field}>
              {key === 'lower' ? 'Lower Limit' : 'Upper Limit'}
              <input
                className={input}
                value={draft[key]}
                placeholder={trace.unit}
                onChange={(e) => edit({ [key]: e.target.value })}
              />
            </label>
          ))}
          <label className={field}>
            Samples Each Side
            <Select value={draft.radius} onChange={(e) => edit({ radius: Number(e.target.value) })}>
              {radii.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </Select>
          </label>
        </div>
        <label className={field}>
          Coaching Cue
          <input
            className={input}
            value={draft.cue}
            maxLength={maxCue}
            onChange={(e) => edit({ cue: e.target.value })}
          />
        </label>
        <div className="flex flex-wrap gap-2">
          <Button onClick={check}>Check Range</Button>
          {plan && (
            <Button variant="secondary" onClick={save}>
              Save Plan
            </Button>
          )}
        </div>
        {error && <p role="alert">{error}</p>}
        {note && <p role="status">{note}</p>}
        {plan && <RangeChart clip={clip} plan={plan} />}
        <label className={field}>
          Load Plan
          <input
            type="file"
            className="w-full text-xs file:mr-2 file:min-h-11 file:rounded file:border file:px-2"
            accept=".json,application/json"
            onChange={(e) => {
              const file = e.currentTarget.files?.[0];
              e.currentTarget.value = '';
              if (file) void load(file);
            }}
          />
        </label>
        <p className="text-xs text-token-muted">
          Plans contain limits, cue, event, sample count and measurement details. Review these for
          identifying text. Loading replaces the current settings. Keep plans private.
        </p>
      </div>
    </details>
  );
}
