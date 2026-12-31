import { useState, useEffect } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { delta, sample, type Registered, type Sample } from './stance';
import { OpticalScene } from './OpticalScene';

interface Pair {
  a: Registered;
  b: Registered;
  i: number;
  j: number;
  limits: [number, number];
}

interface Settings {
  marker: string;
  paired: boolean;
  yaw: number;
  pitch: number;
  opacity: number;
  smooth: boolean;
}

function Status({ name, pose }: { name: string; pose: Sample | null }) {
  if (!pose) return <span>{name} · Clock gap</span>;
  const label = pose.interpolated
    ? 'Interpolated ' + pose.frame.id + '–' + pose.nextId
    : 'Frame ' + pose.frame.id;
  return (
    <span>
      {name} · <span>{label}</span> · {pose.frame.time.toFixed(4)} s
    </span>
  );
}

function usePlayback([lo, hi]: [number, number]) {
  const [seconds, setSeconds] = useState(0);
  const [rate, setRate] = useState(0.25);
  const [start, setStart] = useState<{ wall: number; from: number } | null>(null);
  function seek(value: number) {
    setStart(null);
    setSeconds(Math.max(lo, Math.min(value, hi)));
  }
  function toggle() {
    if (start) {
      setStart(null);
      return;
    }
    const from = seconds >= hi ? lo : seconds;
    setSeconds(from);
    setStart({ wall: performance.now(), from });
  }
  useEffect(() => {
    if (!start) return;
    let raf = 0;
    const tick = () => {
      const t = start.from + ((performance.now() - start.wall) * rate) / 1000;
      setSeconds(Math.min(hi, t));
      if (t >= hi) setStart(null);
      else raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [start, rate, hi]);
  return { seconds, rate, setRate, running: !!start, seek, toggle };
}

/** Step to a strictly earlier or later source observation, including from an interpolated pose. */
function adjacent(a: Registered, i: number, seconds: number, direction: number) {
  const sign = direction > 0 ? 1 : -1;
  const frames = a.frames;
  let k = sign > 0 ? 0 : frames.length - 1;
  while (frames[k] && sign * (frames[k].time - frames[i].time - seconds) <= 1e-9) k += sign;
  return frames[k] ? frames[k].time - frames[i].time : sign * Infinity;
}

export function ComparisonPlayer({ pair, settings }: { pair: Pair; settings: Settings }) {
  const { a, b, i, j, limits } = pair;
  const { seconds, rate, setRate, running, seek, toggle } = usePlayback(limits);
  const { smooth, marker } = settings;
  const poseA = sample(a, i, seconds, smooth),
    poseB = sample(b, j, seconds, smooth);
  const difference = delta(
    poseA?.frame.points[a.names.indexOf(marker)] ?? null,
    poseB?.frame.points[b.names.indexOf(marker)] ?? null,
  );
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap justify-between gap-2 text-xs font-medium tabular-nums">
        <span style={{ color: '#5de5db' }}>
          <Status name="A" pose={poseA} />
        </span>
        <span style={{ color: '#ffad66' }}>
          <Status name="B" pose={poseB} />
        </span>
      </div>
      <OpticalScene {...settings} a={a} b={b} poseA={poseA} poseB={poseB} />
      <div className="flex flex-wrap items-center justify-between gap-1 tabular-nums text-sm">
        <span>{marker} · B − A</span>
        {difference ? (
          <>
            <strong>{Math.round(difference.distance)} mm</strong>
            <span className="text-xs text-white/80">
              Right {Math.round(difference.xyz[0])} · Forward {Math.round(difference.xyz[1])} · Up{' '}
              {Math.round(difference.xyz[2])} mm
            </span>
          </>
        ) : (
          <span>Marker unavailable</span>
        )}
      </div>
      <div>
        <div className="flex justify-between gap-1 text-xs tabular-nums">
          <span>{(limits[0] * 1000).toFixed(0)} ms</span>
          <b>{(seconds * 1000).toFixed(1)} ms</b>
          <span>{(limits[1] * 1000).toFixed(0)} ms</span>
        </div>
        <input
          aria-label="Relative time"
          aria-valuetext={`${(seconds * 1000).toFixed(1)} milliseconds`}
          type="range"
          className="w-full touch-target"
          min={limits[0]}
          max={limits[1]}
          step="any"
          value={seconds}
          onChange={(e) => seek(Number(e.target.value))}
        />
      </div>
      <div className="flex flex-wrap items-center justify-center gap-2">
        <Button size="sm" aria-label={running ? 'Pause comparison' : 'Play comparison'} onClick={toggle}>
          {running ? 'Pause' : 'Play'}
        </Button>
        {[-1, 1].map((direction) => (
          <Button
            size="sm"
            key={direction}
            variant="secondary"
            aria-label={direction < 0 ? 'Previous reference frame' : 'Next reference frame'}
            onClick={() => seek(adjacent(a, i, seconds, direction))}
          >
            {direction < 0 ? '← A' : 'A →'}
          </Button>
        ))}
        <Button size="sm" variant="secondary" onClick={() => seek(0)}>
          Return to zero
        </Button>
        <Select
          inputSize="sm"
          aria-label="Playback rate"
          value={rate}
          onChange={(e) => {
            seek(seconds);
            setRate(Number(e.target.value));
          }}
        >
          {[0.05, 0.1, 0.25, 0.5, 1].map((v) => (
            <option key={v} value={v}>
              {v}×
            </option>
          ))}
        </Select>
      </div>
    </div>
  );
}
