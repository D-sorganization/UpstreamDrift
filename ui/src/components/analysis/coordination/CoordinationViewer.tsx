import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { saveBlob } from '@/utils/saveBlob';
import { exportRows } from './exportRows';
import { Plot } from './Plot';
import { coordinationAxes, temporalAxes } from './scales';
import {
  makePath,
  mismatch,
  nextPosition,
  sampleAt,
  type Alignment,
  type Method,
  type Replay,
  type Track,
  type Observation,
} from './trajectory';
import { useReviewClock } from './useReviewClock';

const labels = { upper_trunk: 'Upper trunk', shoulder_girdle: 'Shoulder girdle' };
const alignments = { elapsed: 'Elapsed time', phase: 'Downswing %' };

function degrees(v: number | null, signed = false) {
  if (v === null) return '—';
  const n = Number(v.toFixed(1));
  return (signed && n > 0 ? '+' : '') + n.toFixed(1).replace('-', '−') + '°';
}

type Clock = ReturnType<typeof useReviewClock>;
function Controls({
  clock,
  points,
  setPoints,
}: {
  clock: Clock;
  points: boolean;
  setPoints: (value: boolean) => void;
}) {
  return (
    <div className="flex items-center flex-wrap gap-3 text-sm">
      <Button size="sm" onClick={clock.toggle}>
        {clock.playing ? 'Pause' : 'Play'}
      </Button>
      <Button size="sm" variant="secondary" onClick={() => clock.seek(0)}>
        Top
      </Button>
      <Button size="sm" variant="secondary" onClick={() => clock.seek(1)}>
        End
      </Button>
      <Select
        aria-label="Playback speed"
        inputSize="sm"
        value={clock.speed}
        onChange={(e) => clock.rate(Number(e.target.value))}
      >
        {[0.05, 0.1, 0.25, 0.5, 1].map((rate) => (
          <option key={rate} value={rate}>
            {rate}×
          </option>
        ))}
      </Select>
      <label className="flex items-center gap-2">
        <input type="checkbox" checked={clock.repeat} onChange={(e) => clock.loop(e.target.checked)} />
        Repeat
      </label>
      <label className="flex items-center gap-2">
        <input type="checkbox" checked={points} onChange={(e) => setPoints(e.target.checked)} />
        Show samples
      </label>
    </div>
  );
}

function Readout({
  side,
  track,
  row,
  source,
  method,
  previous,
  next,
  seek,
}: {
  side: string;
  track: Track;
  row: Observation | null;
  source: Replay;
  method: Method;
  previous: number | null;
  next: number | null;
  seek: (n: number) => void;
}) {
  const [failed, setFailed] = useState(false);
  function download() {
    try {
      const blob = new Blob([exportRows(track, method)], { type: 'text/csv;charset=utf-8' });
      saveBlob(blob, 'downswing-' + side + '-' + method + '.csv');
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }
  const offset = row ? row.time - track.rows[0].time : null;
  return (
    <div
      role="group"
      aria-label={'Trial ' + side}
      className="min-w-0 rounded-lg bg-surface p-3 text-sm tabular-nums"
    >
      <div className="flex flex-wrap justify-between items-center gap-2">
        <strong
          style={{
            color: side === 'A' ? 'var(--sidekick-color-info)' : 'var(--sidekick-color-warning)',
          }}
        >
          {side === 'A' ? '● A · Solid' : '◆ B · Dashed'}
        </strong>
        <span>
          {(track.duration * 1000).toFixed(1)} ms · {track.count}/{track.rows.length} paired
        </span>
      </div>
      <p className="mt-1 text-xs text-token-muted">
        {row && offset !== null
          ? `Sample ${row.index} · ${row.time.toFixed(4)} s · +${(offset * 1000).toFixed(1)} ms`
          : 'Outside recording or in a time gap'}
      </p>
      <dl className="my-2 flex flex-wrap justify-between gap-2">
        <div>
          <dt>Pelvis</dt>
          <dd>{degrees(row?.pelvis ?? null)}</dd>
        </div>
        <div>
          <dt>{labels[method]}</dt>
          <dd>{degrees(row?.upper ?? null)}</dd>
        </div>
        <div>
          <dt>Separation</dt>
          <dd className="font-semibold">{degrees(row?.separation ?? null)}</dd>
        </div>
      </dl>
      {row && row.separation === null && <p>No paired angles at this sample.</p>}
      <div className="flex flex-wrap items-center gap-1">
        <Button
          size="sm"
          variant="secondary"
          aria-label={`Previous ${side} sample`}
          disabled={previous === null}
          disabledReason="No earlier sample"
          onClick={() => previous !== null && seek(previous)}
        >
          −1
        </Button>
        <Button
          size="sm"
          variant="secondary"
          aria-label={`Next ${side} sample`}
          disabled={next === null}
          disabledReason="No later sample"
          onClick={() => next !== null && seek(next)}
        >
          +1
        </Button>
        {row && <span className="ml-1 text-xs">Club markers {row.club} of 3</span>}
      </div>
      <Button className="mt-2" size="sm" variant="secondary" onClick={download}>
        Download {side} CSV
      </Button>
      {failed && <p role="alert">Could not save CSV. Check browser download settings.</p>}
      <p className="mt-2 wrap-anywhere text-xs text-token-muted">
        {source.pelvis.points?.join(' / ')} · {source[method].points?.join(' / ')}
      </p>
    </div>
  );
}

function Choice<K extends string>({
  value,
  options,
  change,
}: {
  value: K;
  options: Record<K, string>;
  change: (value: K) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1">
      {(Object.keys(options) as K[]).map((key) => (
        <Button
          size="sm"
          key={key}
          variant={value === key ? 'primary' : 'secondary'}
          aria-pressed={value === key}
          onClick={() => change(key)}
        >
          {options[key]}
        </Button>
      ))}
    </div>
  );
}

export function CoordinationViewer({ a, b }: { a: Replay; b?: Replay }) {
  const [method, setMethod] = useState<Method>(() =>
    makePath(a, 'upper_trunk').count >= 2 ? 'upper_trunk' : 'shoulder_girdle',
  );
  const [mode, setMode] = useState<Alignment>('elapsed');
  const [points, setPoints] = useState(false);
  const [first, second] = useMemo(
    () => [makePath(a, method), b ? makePath(b, method) : null] as const,
    [a, b, method],
  );
  const error = b
    ? (mismatch(a, b, method) ??
      (second && second.count < 2 ? 'Too few paired observations in B.' : null))
    : null;
  const tracks = useMemo(() => (second && !error ? [first, second] : [first]), [first, second, error]);
  const span = Math.max(...tracks.map((t) => t.duration));
  const clock = useReviewClock(span);
  const { progress, seek } = clock;
  const rows = tracks.map((t) => sampleAt(t, progress, mode, span));
  const [one, two] = rows.map((r) => r?.separation);
  const axes = useMemo(() => coordinationAxes(tracks), [tracks]);
  const timeline = useMemo(() => temporalAxes(tracks, mode), [tracks, mode]);
  const position =
    mode === 'phase' ? (100 * progress).toFixed(1) + '%' : (span * progress * 1000).toFixed(1) + ' ms';
  const common = { tracks, rows, points, progress };
  return (
    <div className="space-y-3 text-token-text">
      <div className="flex flex-wrap justify-between gap-2">
        <Choice
          value={method}
          options={labels}
          change={(key) => {
            seek(0);
            setMethod(key);
          }}
        />
        <Choice
          value={mode}
          options={alignments}
          change={(key) => {
            seek(0);
            setMode(key);
          }}
        />
      </div>
      {first.count < 2 ? (
        <p role="status">Too few paired observations in A. Choose another upper line.</p>
      ) : (
        <>
          {b && error && (
            <p role="status" className="wrap-anywhere">
              B hidden. {error} B uses {b.pelvis.points?.join(' / ') ?? 'no pelvis pair'} ·{' '}
              {b[method].points?.join(' / ') ?? 'no upper pair'}.
            </p>
          )}
          <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,20rem),1fr))] gap-3">
            <Plot
              {...common}
              axes={axes}
              title={'Pelvis versus ' + labels[method].toLowerCase()}
              vertical={labels[method] + ' turn'}
            />
            <Plot
              {...common}
              axes={timeline}
              title={mode === 'phase' ? 'Separation over downswing progress' : 'Separation over time'}
              vertical="Upper minus pelvis"
            />
          </div>
          <div className="flex items-center justify-between gap-2 flex-wrap text-sm tabular-nums">
            <strong>From top · {position}</strong>
            {one != null && two != null && <span>Separation B − A · {degrees(two - one, true)}</span>}
          </div>
          <input
            type="range"
            min={0}
            max={1000}
            value={Math.round(progress * 1000)}
            aria-label="Review position"
            aria-valuetext={position}
            onChange={(e) => seek(Number(e.target.value) / 1000)}
            className="w-full accent-primary"
          />
          <Controls clock={clock} points={points} setPoints={setPoints} />
          <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,19rem),1fr))] gap-3">
            {tracks.map((track, i) => (
              <Readout
                key={i}
                side={i ? 'B' : 'A'}
                track={track}
                row={rows[i]}
                source={i && b ? b : a}
                method={method}
                previous={nextPosition(track, progress, mode, span, -1)}
                next={nextPosition(track, progress, mode, span, 1)}
                seek={seek}
              />
            ))}
          </div>
          <p className="text-xs text-token-muted">
            Open circles mark the top. Squares mark estimated impact. Each cursor uses the nearest
            recorded sample, numbered from zero.{' '}
            {mode === 'phase'
              ? 'The longer trial sets playback duration. Shorter trials are stretched to the same percentage.'
              : 'Time starts at each top. A shorter trial ends early.'}{' '}
            Angles show clockwise turn relative to address. Gaps have no substituted body angles.
          </p>
        </>
      )}
    </div>
  );
}
