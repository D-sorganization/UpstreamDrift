/** Two local GolfMetrics exports, aligned at a coach-selected recorded event. */
import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { PathReview } from './paths/PathReview';
import { Select } from '@/components/ui/Select';
import { ExamplePair } from './examples/ExamplePair';
import { PersonalRange } from './personalRange/PersonalRange';
import { ClipPicker } from './ClipPicker';
import { fmt, suffix } from './traceDisplay';
import { SustainedPanel } from './SustainedPanel';
import { graph, selectTime } from './tracePlot';
import { align, compatible, sample, stepTime, type Clip, type Point } from './traceSamples';
import { ReferenceGroup } from './referenceGroup/ReferenceGroup';
import { SessionReview } from './pairedChanges/SessionReview';
import { EventSheet } from './eventSheet/EventSheet';
import { ReviewTools, ToolSlot } from './ReviewTools';
import { AreaPanel } from './AreaPanel';
import { EventGrid } from './EventGrid';
import { EventBands } from './bands/EventBands';
import { PhaseReview } from './phase/PhaseReview';

const INK = ['#54dfd0', '#ffb36b'];
const time = (n: number) => `${Number(n.toFixed(2))} ms`;
const field = 'flex min-w-0 flex-1 flex-col gap-1';
import { Coordination, type Comparison } from './coordination/Coordination';
import { PAIRING } from './coordination/model';
const title = (key: string) =>
  key.replace(/_/g, ' ').replace(/\b[a-z]/g, (letter) => letter.toUpperCase());

function reading(point: Point | null, unit: string) {
  if (!point) return 'Outside Clip';
  return point.value === null ? 'Gap' : `${fmt(point.value)}${suffix(unit)}`;
}

function Plot({
  comparison,
  lines,
  label,
  unit,
  span,
  event,
  channel,
}: {
  comparison: Comparison;
  lines: Point[][];
  label: string;
  unit: string;
  span: number;
  event: string;
  channel: string;
}) {
  const [cursor, setCursor] = useState(0);
  const view = useMemo(() => graph(lines, span), [lines, span]);
  if (!view) return <p role="status">No measured samples in this window.</p>;
  const { x, first, last, high, low, paths } = view;
  // Zoom clips the drawing. Readings still use the complete clocks, as in EventGrid.
  const points = lines.map((line) => sample(line, cursor));
  const [a, b] = points.map((point) => point?.value);
  const previous = stepTime(view.visible[0], cursor, -1);
  const next = stepTime(view.visible[0], cursor, 1);
  const delta = a == null || b == null ? null : b - a;
  return (
    <div className="rounded-lg bg-[#101c2b] p-4 text-white tabular-nums">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h4 className="font-semibold">
          {label} ({unit === '1' ? 'Unitless' : unit})
        </h4>
        <span>Cursor · {time(cursor)}</span>
      </div>
      <div className="grid grid-cols-[auto_1fr] gap-x-2 text-xs">
        <div className="flex flex-col justify-between py-2 text-right">
          {high === low ? (
            <span className="my-auto">{fmt(low)}</span>
          ) : (
            <>
              <span>{fmt(high)}</span>
              <span>{fmt(low + (high - low) / 2)}</span>
              <span>{fmt(low)}</span>
            </>
          )}
        </div>
        <div className="relative min-w-0">
          <svg
            viewBox="0 0 1000 220"
            preserveAspectRatio="none"
            role="img"
            aria-label={`${label} against milliseconds from event. A solid, B dashed.`}
            className="block h-52 w-full cursor-crosshair touch-pan-y"
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setCursor(selectTime(e, first, last));
            }}
            onPointerMove={(e) => {
              if (e.currentTarget.hasPointerCapture(e.pointerId)) setCursor(selectTime(e, first, last));
            }}
          >
            {[14, 62, 110, 158, 206].map((v) => (
              <line key={v} x2="1000" y1={v} y2={v} stroke="#33465c" />
            ))}
            <line x1={x(0)} x2={x(0)} y2="220" stroke="#a2b6cb" strokeDasharray="4 5" />
            {paths.map((path, i) => (
              <path
                key={i}
                d={path}
                fill="none"
                stroke={INK[i]}
                strokeWidth="2.5"
                strokeDasharray={i ? '7 5' : undefined}
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
            ))}
            <line
              x1={x(cursor)}
              x2={x(cursor)}
              y2="220"
              stroke="white"
              strokeWidth="2"
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          {points.map(
            (point, i) =>
              point &&
              view.inWindow(point) &&
              point.value !== null && (
                <span
                  key={i}
                  className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 border border-white"
                  style={{
                    left: `${x(point.ms) / 10}%`,
                    top: `${view.y(point.value) / 2.2}%`,
                    width: i ? 7 : 11,
                    height: i ? 7 : 11,
                    background: INK[i],
                    borderRadius: i ? 0 : '50%',
                  }}
                />
              ),
          )}
        </div>
        <div className="col-start-2 flex justify-between text-xs">
          <span>{time(first)}</span>
          <span>{time(last)}</span>
        </div>
        <input
          type="range"
          min={first}
          max={last}
          step="any"
          className="col-start-2 min-h-10 w-full accent-white"
          value={cursor}
          aria-label="Review Time"
          aria-valuetext={time(cursor)}
          onKeyDown={(e) => {
            if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
            e.preventDefault();
            setCursor(e.key === 'ArrowLeft' ? previous : next);
          }}
          onChange={(e) => setCursor(Number(e.target.value))}
        />
      </div>
      <div className="flex flex-wrap items-start justify-between gap-3">
        {points.map((point, i) => (
          <div key={i}>
            <div style={{ color: INK[i] }}>{i ? 'B · Dashed' : 'A · Solid'}</div>
            <strong>{reading(point, unit)}</strong>
            {point && (
              <div className="text-xs">
                {time(point.ms)}{!view.inWindow(point) && ' · Outside window'}
              </div>
            )}
          </div>
        ))}
        <div>
          <div>B − A</div>
          <strong>
            {delta === null || !Number.isFinite(delta)
              ? '—'
              : `${Number(fmt(delta)) > 0 ? '+' : ''}${fmt(delta)}${suffix(unit)}`}
          </strong>
        </div>
        <Button variant="secondary" onClick={() => setCursor(0)}>
          To Event
        </Button>
      </div>
      <Coordination {...comparison} colors={INK} span={span} cursor={cursor} seek={setCursor} />
      <p className="mt-3 text-xs">
        Drag to inspect. Left and right arrows step along A. Values use the nearest recorded samples.
        Check both time offsets before interpreting a difference.
      </p>
      <ToolSlot tool="timing">
        <EventGrid
          lines={lines}
          cursor={cursor}
          colors={INK}
          previous={previous}
          next={next}
          seek={setCursor}
          label={label}
          unit={unit}
          event={event}
          channel={channel}
        />
      </ToolSlot>
    </div>
  );
}

function Compare({ a, b }: { a: Clip; b: Clip }) {
  const { channels, events } = useMemo(() => compatible(a, b), [a, b]);
  const [event, setEvent] = useState(events.includes('impact') ? 'impact' : events[0]);
  const [channel, setChannel] = useState(channels[0]);
  const [span, setSpan] = useState(500);
  const [pairing, setPairing] = useState(PAIRING);
  const lines = useMemo(
    () => (event && channel ? align(a, b, event, channel) : null),
    [a, b, event, channel],
  );
  if (!events.length) return <p role="alert">The recordings have no shared event.</p>;
  const paths = <PathReview a={a} b={b} events={events} />;
  if (!lines && (a.paths?.size || b.paths?.size)) return paths;
  if (!lines)
    return (
      <p role="alert">No matching scalar channel. Check units, definitions, frames and conventions.</p>
    );
  const { label, definition, frame, unit } = a.channels.get(channel)!;
  return (
    <>
      {paths}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[1fr_1.5fr_1fr]">
        <label className={field}>
          Align At
          <Select aria-label="Align At" value={event} onChange={(e) => setEvent(e.target.value)}>
            {events.map((key) => (
              <option key={key} value={key}>
                {title(key)}
              </option>
            ))}
          </Select>
        </label>
        <label className={field}>
          Channel
          <Select value={channel} onChange={(e) => setChannel(e.target.value)}>
            {channels.map((key) => (
              <option key={key} value={key}>
                {a.channels.get(key)?.label}
              </option>
            ))}
          </Select>
        </label>
        <label className={field}>
          Window
          <Select value={span} onChange={(e) => setSpan(Number(e.target.value))}>
            {[100, 250, 500, 1000, Infinity].map((n) => (
              <option key={n} value={n}>
                {isFinite(n) ? `±${n} ms` : 'Full Clips'}
              </option>
            ))}
          </Select>
        </label>
      </div>
      <EventBands lines={lines} span={span} unit={unit} colors={INK} />
      <p>
        {definition} · {frame}
      </p>
      <ToolSlot tool="phase">
        <PhaseReview a={a} b={b} channel={channel} events={events} colors={INK} title={title} />
      </ToolSlot>
      <Plot
        key={JSON.stringify([event, channel, String(span)])}
        comparison={{ a, b, event, channel, channels, pairing, setPairing }}
        lines={lines}
        label={label}
        unit={unit}
        event={event}
        channel={channel}
        span={span}
      />
      <ToolSlot tool="peaks">
        <SustainedPanel lines={lines} span={span} label={label} unit={unit} colors={INK} />
      </ToolSlot>
      <p className="text-xs">
        A · {a.source} ({a.calibration})<br />B · {b.source} ({b.calibration})
      </p>
      <ToolSlot tool="sheet">
        <EventSheet a={a} b={b} anchor={event} channel={channel} events={events} />
      </ToolSlot>
      <p className="text-xs">
        {a.world} · {a.convention}. Verify calibration, handedness, club and event definitions.
      </p>
      <ToolSlot tool="area">
        <AreaPanel
          lines={lines}
          span={span}
          colors={INK}
          label={label}
          unit={unit}
          event={title(event)}
        />
      </ToolSlot>
    </>
  );
}

import { ReferenceGroup } from './referenceGroup/ReferenceGroup';
import { SessionReview } from './pairedChanges/SessionReview';

export function TraceReview() {
  const [a, setA] = useState<Clip | null>(null);
  const [b, setB] = useState<Clip | null>(null);
  const [revision, revise] = useState(0);
  const [version, setVersion] = useState(0);
  return (
    <details className="rounded-lg border border-token-border p-3 text-sm wrap-anywhere">
      <summary className="cursor-pointer font-semibold">Compare Two Swings</summary>
      <div className="mt-3 space-y-3">
        <p>Choose a player GolfMetrics JSON for a personal range. Add a reference to compare two swings. Both files stay on this device.</p>
        <ExamplePair key={'examples-' + version} a={a} b={b} empty={revision === 0}
          load={(driver, iron) => {
            setA(driver);
            setB(iron);
            revise(n => n + 1);
          }} />
        <div key={version} className="grid gap-3 sm:grid-cols-2">
          <ClipPicker
            label="Reference Clip"
            onLoad={(clip) => {
              setA(clip);
              revise((n) => n + 1);
            }}
          />
          <ClipPicker
            label="Player Clip"
            onLoad={(clip) => {
              setB(clip);
              revise((n) => n + 1);
            }}
          />
        </div>
        {b && <PersonalRange clip={b} />}
        <ReviewTools paired={Boolean(a && b)}>
          {a && b && <Compare key={revision} a={a} b={b} />}
          {a && <SessionReview example={a} />}
          {b && <ToolSlot tool="group"><ReferenceGroup player={b} /></ToolSlot>}
        </ReviewTools>
        <Button
          variant="secondary"
          onClick={() => {
            setA(null);
            setB(null);
            revise(0);
            setVersion(version + 1);
          }}
        >
          Clear Clips
        </Button>
      </div>
    </details>
  );
}
