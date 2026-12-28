import { useState, useMemo } from 'react';
import type { Clip } from '@/components/analysis/traceReview/traceSamples';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { connect, holdout, signal, signed, type Pin } from './map';
import { SignalPlot } from './SignalPlot';

interface Registration {
  first: Pin;
  last?: Pin;
  check?: Pin;
}
type Context = { clip: Clip; time: number; duration: number; seek: (s: number) => void };
const field = 'flex min-w-0 flex-col gap-1 text-xs';
const pinLabel = ({ event, video }: Pin) => event + ' at ' + video.toFixed(4) + ' s';

export function PinEditor({ clip, time, duration, seek }: Context) {
  const events = useMemo(() => [...clip.events].sort(([, a], [, b]) => a - b), [clip]);
  const [event, choose] = useState(events[0][0]);
  const [pins, setPins] = useState<Registration>();
  const [error, setError] = useState('');
  const [key, select] = useState([...clip.channels.keys()][0]);
  const [gap, limit] = useState(10);
  const first = pins?.first,
    last = pins?.last;
  const clock = useMemo(
    () => (first ? connect(clip, duration, first, last) : null),
    [clip, duration, first, last],
  );
  const trace = useMemo(
    () => (clock ? signal(clip, key, clock, gap) : null),
    [clip, key, clock, gap],
  );

  function register(action: 'first' | 'last' | 'check') {
    seek(time);
    setError('');
    const pin = { event, video: time };
    try {
      if (action === 'first') {
        connect(clip, duration, pin);
        setPins({ first: pin });
        choose(events[events.length - 1][0]);
      } else if (action === 'last' && first) {
        connect(clip, duration, first, pin);
        setPins({ first, last: pin });
        const middle = events.find(
          ([, index]) =>
            index > clip.events.get(first.event)! && index < clip.events.get(pin.event)!,
        );
        if (middle) choose(middle[0]);
      } else if (clock && pins) {
        holdout(clip, clock, pin);
        setPins({ ...pins, check: pin });
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Cannot place this pin.');
    }
  }

  return (
    <div className="min-w-0 space-y-3 text-sm">
      <div className="grid grid-cols-[minmax(0,1fr)_auto] gap-2">
        <label className={field}>
          Signal
          <Select
            inputSize="sm"
            aria-label="Signal"
            value={key}
            onChange={(e) => select(e.target.value)}
          >
            {[...clip.channels].map(([name, ch]) => (
              <option key={name} value={name}>
                {ch.label} · {ch.unit}
              </option>
            ))}
          </Select>
        </label>
        <label className={field}>
          Maximum step
          <Select
            inputSize="sm"
            aria-label="Maximum step"
            value={gap}
            onChange={(e) => limit(+e.target.value)}
          >
            {[4, 6, 10, 20, 40, 80].map((n) => (
              <option key={n} value={n}>
                {n} ms
              </option>
            ))}
          </Select>
        </label>
      </div>
      {trace && <SignalPlot time={time} seek={seek} trace={trace} />}
      <label className={field}>
        Recorded event
        <Select
          inputSize="sm"
          aria-label="Recorded event"
          value={event}
          onChange={(e) => choose(e.target.value)}
        >
          {events.map(([name, index]) => (
            <option key={name} value={name}>
              {name} · {clip.times[index].toFixed(4)} s
            </option>
          ))}
        </Select>
      </label>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" onClick={() => register('first')}>
          Set first
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={!first}
          disabledReason="Set the first event"
          onClick={() => register('last')}
        >
          Set second
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={!first}
          disabledReason="Set the first event"
          onClick={() => register('check')}
        >
          Check event
        </Button>
        {first && (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              setPins(undefined);
              setError('');
            }}
          >
            Clear pins
          </Button>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      {!first && (
        <p>
          Find a recorded event on film and set the first pin here. Add a later event to measure the
          clock rate between pins.
        </p>
      )}
      {first && clock && (
        <div className="space-y-1 rounded-lg bg-surface-muted p-3 text-xs tabular-nums">
          <p>
            {pinLabel(first)}
            {last && ' → ' + pinLabel(last)}
          </p>
          <p>
            <strong>{clock.rate.toFixed(4)}×</strong> recorded / video ·{' '}
            {last ? 'Between pins only' : 'Assumes equal rates'}
          </p>
          {pins?.check && (
            <p>
              {pinLabel(pins.check)} · {signed(holdout(clip, clock, pins.check))} observed minus
              predicted
            </p>
          )}
          <p className="text-token-muted">
            Check a different event against the prediction. Setting the first pin again resets the
            others.
          </p>
        </div>
      )}
      <details className="text-xs text-token-muted">
        <summary className="cursor-pointer">How timing works</summary>
        <p>
          The chart follows video seconds. Maximum step applies to the recorded clock. Longer
          intervals break the line. The nearest sample must be within half a step. Its offset is
          sample time minus mapped time. Use the arrow keys on the chart slider to step by sample.
        </p>
        <p>
          A frame may span several measurements. Manual pins cannot establish camera exposure times
          or prove synchronization.
        </p>
      </details>
    </div>
  );
}
