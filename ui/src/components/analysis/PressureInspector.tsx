import { useEffect, useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { GroundReactionResponse } from '@/api/groundReaction';
import {
  pressureClock,
  pressureChannel,
  pressurePlane,
  sampleIndex,
  type Channel,
  type PressureClock,
  type PressureRow,
  type Plane,
} from './pressureReplay';
import { VerticalForceHistory } from './VerticalForceHistory';
import { PressurePlane, PressureReadings } from './PressurePlane';

interface InspectorProps {
  data: GroundReactionResponse;
  rows: PressureRow[];
}
interface ReplayProps {
  clock: PressureClock;
  plane: Plane;
  channels: Channel[];
  qualified?: boolean | null;
}

/** A playback cursor on observed samples only. Stop before crossing a discontinuity. */
function useSamplePlayer(clock: PressureClock) {
  const { times, gapBefore } = clock;
  const [index, setIndex] = useState(0);
  const [event, setEvent] = useState('');
  const [rate, setRate] = useState(0.25);
  const [start, setStart] = useState<{ wall: number; index: number } | null>(null);
  const last = times.length - 1;
  function seek(i: number, name = '') {
    setStart(null);
    setEvent(name);
    setIndex(i);
  }
  function toggle() {
    if (start) {
      setStart(null);
      return;
    }
    const first = index === last ? 0 : index;
    setIndex(first);
    setEvent('');
    setStart({ wall: performance.now(), index: first });
  }
  useEffect(() => {
    if (!start) return;
    let raf = 0;
    let end = start.index;
    while (end < last && !gapBefore[end + 1]) end++;
    const tick = () => {
      const time = times[start.index] + (rate * (performance.now() - start.wall)) / 1000;
      if (time >= times[end]) {
        setIndex(end);
        setStart(null);
        return;
      }
      setIndex(sampleIndex(times, time));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [times, gapBefore, last, rate, start]);
  return { index, seek, toggle, playing: !!start, last, event, rate, setRate };
}

function sampleOffset(sample: number, eventTime: number) {
  const ms = (sample - eventTime) * 1000;
  return (ms < 0 ? '−' : ms > 0 ? '+' : '') + Math.abs(ms).toFixed(1) + ' ms';
}

function SampleControls({
  clock,
  player,
}: {
  clock: PressureClock;
  player: ReturnType<typeof useSamplePlayer>;
}) {
  const { index, seek, toggle, event, last, playing } = player;
  const mark = clock.events.find((e) => e.name === event);
  const time = clock.times[index];
  return (
    <>
      {' '}
      <div>
        <div className="flex flex-wrap justify-between gap-2 text-xs tabular-nums">
          <b>{time.toFixed(4)} s</b>
          <span>
            Sample {index + 1} of {last + 1}
          </span>
        </div>
        <input
          type="range"
          aria-label="Pressure sample"
          className="block w-full touch-target"
          min={0}
          max={last}
          value={index}
          aria-valuetext={`${time.toFixed(4)} seconds`}
          onChange={(e) => seek(Number(e.target.value))}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            variant="secondary"
            aria-label="Previous sample"
            disabled={index === 0}
            disabledReason="First sample"
            onClick={() => seek(index - 1)}
          >
            ←
          </Button>
          <Button
            size="sm"
            aria-label={playing ? 'Pause pressure replay' : 'Play pressure replay'}
            onClick={toggle}
          >
            {playing ? 'Pause' : 'Play'}
          </Button>
          <Button
            size="sm"
            variant="secondary"
            aria-label="Next sample"
            disabled={index === last}
            disabledReason="Last sample"
            onClick={() => seek(index + 1)}
          >
            →
          </Button>
          {clock.events.length > 0 && (
            <Select
              inputSize="sm"
              className="max-w-full"
              aria-label="Jump to event"
              value={event}
              onChange={(e) => {
                const chosen = clock.events.find((mark) => mark.name === e.target.value);
                seek(chosen?.index ?? index, chosen?.name);
              }}
            >
              <option value="">Jump to event</option>
              {clock.events.map((e) => (
                <option key={e.name} value={e.name}>
                  {e.name} · {e.time.toFixed(4)} s
                </option>
              ))}
            </Select>
          )}
        </div>
      </div>
      {mark && (
        <p className="text-xs">
          Nearest sample · {sampleOffset(time, mark.time)} from {mark.name}
        </p>
      )}
      {clock.gapBefore[index + 1] && (
        <p role="status" className="text-xs">
          Clock gap ahead. Select Next sample to continue.
        </p>
      )}
    </>
  );
}

function PressureReplay({ clock, plane, channels, qualified }: ReplayProps) {
  const model = useMemo(() => channels.filter((c) => !c.dashed), [channels]);
  const measured = useMemo(() => channels.filter((c) => c.dashed), [channels]);
  const [plate, setPlate] = useState(!model.length);
  const [history, setHistory] = useState(0.3);
  const [focus, setFocus] = useState('');
  const player = useSamplePlayer(clock);
  const { index, seek, rate, setRate } = player;
  const source = plate ? measured : model;
  const shown = useMemo(
    () => (focus ? source.filter((row) => row.key === focus) : source),
    [source, focus],
  );
  const view = useMemo(
    () => (focus ? (pressurePlane(channels.filter((row) => row.key === focus)) ?? plane) : plane),
    [channels, focus, plane],
  );
  return (
    <section
      aria-label="Pressure replay"
      className="mt-2 space-y-3 rounded-lg border border-token-border bg-canvas p-3 text-sm text-token-text"
    >
      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs">
          Pressure source
          <Select
            inputSize="sm"
            className="mt-1 block"
            value={plate ? 'plate' : 'model'}
            onChange={(e) => {
              seek(index);
              const next = e.target.value === 'plate';
              if (!channels.some((row) => row.dashed === next && row.key === focus)) setFocus('');
              setPlate(next);
            }}
          >
            {model.length > 0 && <option value="model">Model</option>}
            {measured.length > 0 && <option value="plate">Plate</option>}
          </Select>
        </label>
        <label className="text-xs">
          Map focus
          <Select
            inputSize="sm"
            className="mt-1 block max-w-full"
            value={focus}
            onChange={(e) => setFocus(e.target.value)}
          >
            <option value="">All traces</option>
            {source.map((c) => (
              <option key={c.key} value={c.key}>
                {c.label}
              </option>
            ))}
          </Select>
        </label>
        <label className="text-xs">
          Trail length
          <Select
            inputSize="sm"
            className="mt-1 block"
            value={history}
            onChange={(e) => setHistory(Number(e.target.value))}
          >
            <option value="0">Point only</option>
            {[0.05, 0.15, 0.3, 0.6].map((t) => (
              <option key={t} value={t}>
                {t * 1000} ms
              </option>
            ))}
          </Select>
        </label>
        <label className="text-xs">
          Replay speed
          <Select
            inputSize="sm"
            className="mt-1 block"
            value={rate}
            onChange={(e) => {
              seek(index);
              setRate(Number(e.target.value));
            }}
          >
            {[0.1, 0.25, 0.5, 1].map((t) => (
              <option key={t} value={t}>
                {t}×
              </option>
            ))}
          </Select>
        </label>
      </div>
      {plate && (
        <p className="text-xs">
          {qualified === true
            ? 'Plate with recorded qualification'
            : qualified === false
              ? 'Unqualified plate'
              : 'Plate qualification unknown'}{' '}
          · Aligned to model time
        </p>
      )}
      <div className="grid gap-3 lg:grid-cols-[minmax(0,2fr)_minmax(140px,1fr)]">
        <div>
          <PressurePlane plane={view} clock={clock} index={index} history={history} channels={shown} />
        </div>
        <PressureReadings channels={shown} index={index} />
      </div>
      <VerticalForceHistory channels={shown} clock={clock} index={index} />
      <SampleControls clock={clock} player={player} />
      <p className="text-xs text-token-muted">
        Vertical load and centre of pressure. Missing locations break the trail. Plate events begin with{' '}
        <code>force.</code>
      </p>
    </section>
  );
}

/** Lazy opt-in. A new response invalidates the open replay and cancels its frame callbacks. */
export function PressureInspector({ data, rows }: InspectorProps) {
  const replay = useMemo(() => {
    const clock = pressureClock(data.time_s ?? [], data.events ?? {});
    if (!clock) return null;
    const channels = rows.map((row) => pressureChannel(row, data)).filter((c): c is Channel => !!c);
    const plane = pressurePlane(channels);
    return plane ? { clock, plane, channels, qualified: data.measured_qualified } : null;
  }, [data, rows]);
  const [selected, setSelected] = useState<PressureClock | null>(null);
  if (!replay) return null;
  const open = selected === replay.clock;
  return (
    <div className="mb-3">
      <Button
        size="sm"
        variant="secondary"
        aria-expanded={open}
        onClick={() => setSelected(open ? null : replay.clock)}
      >
        Inspect pressure movement
      </Button>
      {open && <PressureReplay {...replay} />}
    </div>
  );
}
