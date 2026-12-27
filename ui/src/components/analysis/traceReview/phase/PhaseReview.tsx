import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { Clip } from '../traceSamples';
import { checkpoints, INTERVALS } from './checkpoints';
import { PhasePlot } from './PhasePlot';

type Props = {
  a: Clip;
  b: Clip;
  channel: string;
  events: string[];
  colors: string[];
  title: (key: string) => string;
};

const field = 'flex min-w-0 flex-1 flex-col gap-1';

function Controls({ a, b, channel, events, colors, title }: Props) {
  const ordered = useMemo(() => [...events].sort((x, y) => a.events.get(x)! - a.events.get(y)!), [a, events]);
  const swing = events.includes('top') && events.includes('impact');
  const [from, start] = useState(swing ? 'top' : ordered[0]);
  const [to, end] = useState(swing ? 'impact' : ordered[ordered.length - 1]);
  const [steps, count] = useState(10);
  const [limit, tolerate] = useState(2.5);
  const review = useMemo(() => {
    try {
      return checkpoints(a, b, from, to, channel, steps, limit);
    } catch (error) {
      if (error instanceof RangeError) return error.message;
      throw error;
    }
  }, [a, b, from, to, channel, steps, limit]);
  const { label, unit } = a.channels.get(channel)!;
  const picker = (name: string, value: string, change: (value: string) => void) =>
    <label className={field}>
      {name}
      <Select className="w-full min-w-0" value={value} onChange={e => change(e.target.value)}>
        {ordered.map(key => <option key={key} value={key}>{title(key)}</option>)}
      </Select>
    </label>;
  return <section aria-label="Compare Phase" className="mt-3 min-w-0 space-y-3">
    <p>Compare the same fraction of elapsed time between two events. Equal progress can show different poses.</p>
    <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
      {picker('Phase Start', from, start)}
      {picker('Phase End', to, end)}
      <label className={field}>
        Phase Intervals
        <Select value={steps} onChange={e => count(Number(e.target.value))}>
          {INTERVALS.map(n => <option key={n} value={n}>{n} × {100 / n}%</option>)}
        </Select>
      </label>
      <label className={field}>
        Tolerance
        <Select value={limit} onChange={e => tolerate(Number(e.target.value))}>
          {[0, 1, 2.5].map(n => <option key={n} value={n}>{n ? `±${n} points` : 'Exact'}</option>)}
        </Select>
      </label>
    </div>
    {typeof review === 'string' ? <p role="status">{review}</p> :
      <PhasePlot key={steps} {...review} label={label} unit={unit} colors={colors} />}
    <p className="text-xs">Bars show real duration. The slider selects a target percentage.
      Check actual elapsed times, percentages and zero-based sample numbers below it.
      Tolerance is in percentage points. A gap stays empty. Compare only linear measurements.</p>
  </section>;
}

export function PhaseReview(props: Props) {
  const [open, toggle] = useState(false);
  if (props.events.length < 2) return null;
  return <div>
    <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>Phase Checkpoints</Button>
    {open && <Controls {...props} />}
  </div>;
}
