import { useId, useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { durationProfile, durations, type Duration, type Peak, type Profile } from './sustained';
import { fmt, suffix } from './traceDisplay';
import type { Point } from './traceSamples';

interface Props {
  lines: Point[][];
  span: number;
  label: string;
  unit: string;
  colors: string[];
}

const names = ['A · Reference', 'B · Player'];
const number = (n: number) => fmt(n).replace(/^-/, '−');
const when = (ms: number) => String(Number(ms.toFixed(2))).replace(/^-/, '−');
const duration = (ms: Duration) => (ms ? ms + ' ms' : 'Sample');

function difference(a: Peak | null, b: Peak | null) {
  if (!a || !b) return null;
  const change = b.value - a.value;
  return Number.isFinite(change) ? (change > 0 ? '+' : '') + number(change) : null;
}

interface Selection {
  profiles: Profile[];
  width: Duration;
}
type Shown = Selection & Pick<Props, 'label' | 'colors'>;

function Timing({ profiles, width, label, colors }: Shown) {
  const rows = profiles.map((profile) => profile[width]);
  // Keep the event axis fixed while the coach switches durations.
  const edges = profiles.flatMap((profile) =>
    durations.flatMap((ms) => {
      const peak = profile[ms];
      return peak ? [peak.start, peak.start + ms] : [];
    }),
  );
  const extent = 10 * Math.ceil(Math.max(10, ...edges.map(Math.abs)) / 10);
  const position = (t: number) => 160 + (t / extent) * 146;
  return (
    <div>
      <svg
        role="img"
        aria-label={label + ' · ' + duration(width) + ' peak positions relative to the event'}
        viewBox="0 0 320 52"
        className="mx-auto block w-full max-w-xl"
      >
        <path d="M160 0V52" stroke="currentColor" strokeDasharray="2 2" opacity={0.7} />
        {rows.map((peak, i) => {
          const y = i ? 39 : 13;
          const x = peak ? position(peak.start) : 0;
          const end = peak ? position(peak.start + width) : 0;
          return (
            <g key={i} fill={colors[i]}>
              <path d={'M14 ' + y + 'H306'} stroke="currentColor" opacity={0.2} />
              {peak && (
                <>
                  <rect x={x} y={y - 6} width={end - x} height={12} opacity={0.55} />
                  {i ? (
                    <rect x={(x + end) / 2 - 4} y={y - 4} width={8} height={8} />
                  ) : (
                    <circle cx={(x + end) / 2} cy={y} r={4} />
                  )}
                </>
              )}
            </g>
          );
        })}
      </svg>
      <div className="mx-auto flex max-w-xl justify-between text-xs">
        <span>−{when(extent)} ms</span>
        <span>Event</span>
        <span>+{when(extent)} ms</span>
      </div>
    </div>
  );
}

function Selected({ profiles, width, label, colors, unit }: Shown & Pick<Props, 'unit'>) {
  const peaks = profiles.map((p) => p[width]);
  const delta = difference(peaks[0], peaks[1]);
  return (
    <div role="group" aria-label="Selected peaks" className="space-y-3 tabular-nums">
      <div className="flex flex-wrap justify-between gap-1 font-medium">
        <span>{width ? duration(width) + ' mean' : 'Sample maximum'}</span>
        <span aria-live="polite">
          {delta === null ? (
            'No difference available'
          ) : (
            <>
              <span>B − A · </span>
              <strong>{delta + suffix(unit)}</strong>
            </>
          )}
        </span>
      </div>
      {peaks.some(Boolean) && <Timing profiles={profiles} width={width} label={label} colors={colors} />}
      <div className="grid grid-cols-2 gap-2">
        {peaks.map((peak, i) => (
          <div className="min-w-0 rounded-md border border-token-border p-2 text-xs" key={i}>
            <div>
              <span aria-hidden="true" style={{ color: colors[i] }}>
                {i ? '■ ' : '● '}
              </span>
              {names[i]}
            </div>
            {peak ? (
              <>
                <strong className="my-1 block text-base">
                  {number(peak.value) + suffix(unit)}
                </strong>
                <div>
                  {when(peak.start)}
                  {width ? ' to ' + when(peak.start + width) : ''}&nbsp;ms
                </div>
                {peak.tied && <div className="font-medium">Tied · earliest</div>}
                {peak.edge && <div className="font-medium">At boundary</div>}
              </>
            ) : (
              <p>{width ? 'No complete interval' : 'No reading'}</p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

function ProfileRows({
  profiles,
  width,
  select,
}: Selection & { select: (width: Duration) => void }) {
  const id = useId();
  return (
    <div className="@container space-y-1 text-xs tabular-nums">
      <div className="grid grid-cols-3 @[19rem]:grid-cols-4 gap-1 px-2 text-right">
        <span className="whitespace-nowrap text-left">Duration</span>
        <span>A</span>
        <span>B</span>
        <span className="hidden @[19rem]:block">B − A</span>
      </div>
      {durations.map((ms) => {
        const [a, b] = profiles.map((p) => p[ms]);
        return (
          <Button
            key={ms}
            aria-pressed={width === ms}
            aria-label={'Inspect ' + duration(ms)}
            aria-describedby={id + ms}
            variant={width === ms ? 'primary' : 'secondary'}
            onClick={() => select(ms)}
            size="sm"
            className="min-h-11 w-full"
          >
            <span className="sr-only" id={id + ms}>
              A {a ? number(a.value) : 'unavailable'}, B {b ? number(b.value) : 'unavailable'}, B
              minus A {difference(a, b) ?? 'unavailable'}
            </span>
            <span className="grid w-full grid-cols-3 @[19rem]:grid-cols-4 items-center gap-1 text-right">
              <span className="text-left">{duration(ms)}</span>
              <span>{a ? number(a.value) : '—'}</span>
              <span>{b ? number(b.value) : '—'}</span>
              <span className="hidden @[19rem]:block">{difference(a, b) ?? '—'}</span>
            </span>
          </Button>
        );
      })}
    </div>
  );
}

function Study({ lines, span, label, unit, colors }: Props) {
  const [width, select] = useState<Duration>(25);
  const [bridge, setBridge] = useState(10);
  const data = useMemo(() => {
    try {
      if (lines.length !== 2) throw new RangeError('Choose two aligned traces.');
      return lines.map((line) => durationProfile(line, span, bridge));
    } catch (error) {
      if (error instanceof RangeError) return error.message;
      throw error;
    }
  }, [lines, span, bridge]);
  return (
    <div className="space-y-4 pt-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <strong>
          {label}
          {suffix(unit)}
        </strong>
        <label className="flex flex-wrap items-center gap-2 text-xs">
          Largest step
          <Select inputSize="sm" value={bridge} onChange={(e) => setBridge(Number(e.target.value))}>
            {[2, 5, 10, 20, 40, 50].map((n) => (
              <option key={n} value={n}>
                {n} ms
              </option>
            ))}
          </Select>
        </label>
      </div>
      {typeof data === 'string' ? (
        <p role="alert">{data}</p>
      ) : (
        <>
          <p className="text-xs">
            Each row compares the highest signed value or time average in each trace. Choose a
            duration to see when the peaks occur. They can occur at different times.
          </p>
          <ProfileRows profiles={data} width={width} select={select} />
          <Selected profiles={data} width={width} unit={unit} label={label} colors={colors} />
          <p className="text-xs">
            Bars show estimated intervals. Symbols mark their centers. The search joins neighboring
            readings with straight lines only within the selected window. A missing sample or a step
            longer than either the limit or half the duration ends a run. A boundary can truncate a
            peak. Use continuous scalar channels without angle wrapping.
          </p>
        </>
      )}
    </div>
  );
}

export function SustainedPanel(props: Props) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-token-border p-3">
      <Button
        variant="secondary"
        className="min-h-11"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        Sustained peaks
      </Button>
      {open && <Study {...props} />}
    </div>
  );
}
