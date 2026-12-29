import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { saveBlob } from '@/utils/saveBlob';
import type { Clip } from '../traceSamples';

type Pair = typeof import('./pair');
type Load = (a: Clip, b: Clip) => void;

function TryPair({ load }: { load: (pair: Pair) => void }) {
  const ticket = useRef(0);
  const [status, setStatus] = useState<'ready' | 'loading' | 'error'>('ready');
  useEffect(() => () => { ticket.current++; }, []);
  async function open() {
    const id = ++ticket.current;
    setStatus('loading');
    try {
      const pair = await import('./pair');
      if (ticket.current === id) load(pair);
    } catch {
      if (ticket.current === id) setStatus('error');
    }
  }
  return <div className="flex flex-wrap items-center gap-2">
    <Button variant="secondary" onClick={open} disabled={status === 'loading'}>
      {status === 'loading' ? 'Loading Examples…' : 'Try Driver and Iron'}
    </Button>
    <span className="text-xs">Two optical trials · arm marker angles</span>
    {status === 'error' && <p role="alert">Could not open the examples. Retry or choose local files.</p>}
  </div>;
}

function save({ name, raw }: Pair['driverTrial'] | Pair['ironTrial']) {
  saveBlob(new Blob([JSON.stringify(raw)], { type: 'application/json' }), name.toLowerCase() + '-arm.json');
}

type Props = { a: Clip | null; b: Clip | null; empty: boolean; load: Load };

/** Offer the bundled files only until a file selection starts or the comparison is cleared. */
export function ExamplePair({ a, b, empty, load }: Props) {
  const [pair, remember] = useState<Pair | null>(null);
  if (empty) return <TryPair load={result => {
    remember(result);
    load(result.driverTrial.clip, result.ironTrial.clip);
  }} />;
  if (!pair) return null;
  const visible = [pair.driverTrial, pair.ironTrial].filter(({ clip }) => clip === a || clip === b);
  if (!visible.length) return null;
  return <aside aria-label="Optical Examples" className="space-y-2 rounded border border-token-border p-3">
    <p>These examples use different clubs. Each is one trial. Neither defines a professional range.</p>
    {visible.map(({ name, raw }) => {
      const { impact, tour_baseline_impact: baseline } = raw.events;
      return <p key={name}>
        {name === 'Driver' ? 'A · Driver' : 'B · 7-iron'} · Impact #{impact} · Tour Baseline Impact #{baseline}
      </p>;
    })}
    <p className="text-xs">Choose either estimate under Align At. Sample indices start at zero.
      Neither estimate verifies contact. The included angle is 180° at a straight arm.</p>
    <div className="flex flex-wrap gap-2">
      {visible.map(trial => <Button key={trial.name} variant="secondary" onClick={() => save(trial)}>
        Save {trial.name} Example
      </Button>)}
    </div>
  </aside>;
}
