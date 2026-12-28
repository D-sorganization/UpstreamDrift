import { stepTime } from '../traceSamples';
import { useEffect, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { PathPlot, Reading } from './PathPlot';
import { currentPoint, type Moment, type Plane } from './paths';

interface Props {
  tracks: Moment[][];
  sources: string[];
}

/** Run against one monotonic origin. Rendering delays skip pictures without stretching time. */
export function Replay({ tracks, sources }: Props) {
  const start = Math.min(...tracks.map((t) => t[0].ms));
  const end = Math.max(...tracks.map((t) => t[t.length - 1].ms));
  const [cursor, move] = useState(0);
  const [anchor, run] = useState<{ at: number; from: number } | null>(null);
  const [rate, speed] = useState(0.25);
  const [limit, allow] = useState(12);
  const [tail, setTail] = useState(50);
  const samples = tracks.map((line) => currentPoint(line, cursor, limit));
  const [plane, view] = useState<Plane>('XY');
  function seek(ms: number) {
    run(null);
    move(Math.max(start, Math.min(end, ms)));
  }
  function play() {
    const from = cursor === end ? start : cursor;
    move(from);
    run({ at: performance.now(), from });
  }
  useEffect(() => {
    if (!anchor) return;
    const { at, from } = anchor;
    let frame = requestAnimationFrame(tick);
    function tick(t: number) {
      const ms = from + Math.max(0, t - at) * rate;
      move(Math.min(end, ms));
      if (ms < end) frame = requestAnimationFrame(tick);
      else run(null);
    }
    const stop = () => run(null);
    document.addEventListener('visibilitychange', stop);
    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener('visibilitychange', stop);
    };
  }, [anchor, end, rate]);
  function step(i: number, direction: -1 | 1) {
    const ms = stepTime(tracks[i], cursor, direction);
    return (
      <Button
        key={direction}
        variant="secondary"
        size="sm"
        disabled={ms === cursor}
        onClick={() => seek(ms)}
      >
        {direction === 1 ? 'Next ' : 'Previous '}
        {i ? 'B' : 'A'}
      </Button>
    );
  }
  return (
    <div className="grid gap-3 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      <PathPlot
        tracks={tracks}
        tail={tail}
        samples={samples}
        cursor={cursor}
        plane={plane}
        limit={limit}
      />
      <div className="min-w-0 space-y-3">
        <p className="text-xl font-semibold tabular-nums">{Number(cursor.toFixed(3))} ms</p>
        <input
          type="range"
          className="sidekick-focus-ring min-h-11 w-full"
          aria-label="Path time"
          aria-valuetext={Number(cursor.toFixed(3)) + ' milliseconds from event'}
          min={start}
          max={end}
          disabled={start === end}
          step="any"
          value={cursor}
          onChange={(e) => seek(Number(e.target.value))}
          onKeyDown={(e) => {
            if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
              e.preventDefault();
              seek(stepTime(tracks[0], cursor, e.key === 'ArrowLeft' ? -1 : 1));
            }
          }}
        />
        <div className="flex justify-between text-xs tabular-nums">
          <span>{start} ms</span>
          <span>{end} ms</span>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button disabled={start === end} onClick={anchor ? () => run(null) : play}>
            {anchor ? 'Pause' : 'Play'}
          </Button>
          <Button variant="secondary" onClick={() => seek(start)}>
            Start
          </Button>
          <Button variant="secondary" onClick={() => seek(0)}>
            Event
          </Button>
        </div>
        <div className="grid grid-cols-2 gap-2">
          {tracks.map((_, i) => (
            <div className="grid gap-2" key={i}>
              {step(i, -1)}
              {step(i, 1)}
            </div>
          ))}
        </div>
        <div className="flex flex-wrap gap-2">
          <label>
            Projection
            <Select className="block" value={plane} onChange={(e) => view(e.target.value as Plane)}>
              {['XY', 'XZ', 'ZY'].map((p) => (
                <option key={p}>{p}</option>
              ))}
            </Select>
          </label>
          <label>
            Recent samples
            <Select
              className="block"
              value={tail}
              onChange={(e) => setTail(Number(e.target.value))}
            >
              {[0, 25, 50, 100].map((n) => (
                <option key={n} value={n}>
                  {n ? n + ' ms' : 'Off'}
                </option>
              ))}
            </Select>
          </label>
          <label>
            Rate
            <Select
              className="block"
              value={rate}
              onChange={(e) => {
                run(null);
                speed(Number(e.target.value));
              }}
            >
              {[0.05, 0.1, 0.25, 0.5, 1].map((r) => (
                <option value={r} key={r}>
                  {r}×
                </option>
              ))}
            </Select>
          </label>
          <label>
            Maximum gap
            <Select className="block" value={limit} onChange={(e) => allow(Number(e.target.value))}>
              {[2, 5, 12, 25, 50, 100].map((r) => (
                <option value={r} key={r}>
                  {r} ms
                </option>
              ))}
            </Select>
          </label>
        </div>
        <p className="text-xs">
          Left and right arrows step A on the slider. Each symbol holds the last observed sample for
          up to the maximum gap. Missing positions and wider intervals break the line. Samples start
          at index 0. The fading dots show up to 48 recent samples.
        </p>
      </div>
      <div className="grid gap-2 sm:grid-cols-2 md:col-span-2">
        {samples.map((point, i) => (
          <Reading key={i} i={i} source={sources[i]} point={point} />
        ))}
      </div>
    </div>
  );
}
