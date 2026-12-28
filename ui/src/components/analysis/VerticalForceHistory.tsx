import { useMemo } from 'react';
import { availableRange, pathSegments } from '@/api/groundReaction';
import { continuousPaths, type Channel, type PressureClock } from './pressureReplay';

interface Props {
  channels: Channel[];
  clock: PressureClock;
  index: number;
}

const WIDTH = 420;
const HEIGHT = 64;

/** Retain actual sample spacing. The unchanging traces are separate from the moving time cursor. */
export function VerticalForceHistory({ channels, clock, index }: Props) {
  const { times, gapBefore } = clock;
  const first = times[0],
    last = times[times.length - 1];
  const history = useMemo(() => {
    const range = availableRange(channels.map((c) => c.load));
    if (!range) return null;
    const low = Math.min(0, range[0]),
      high = Math.max(1, range[1]);
    const paths = channels.map((channel) => {
      const d = continuousPaths(gapBefore, 0, times.length - 1, (start, end) =>
        pathSegments(
          times.slice(start, end),
          channel.load.slice(start, end),
          0,
          WIDTH,
          4,
          HEIGHT - 4,
          [first, last],
          [low, high],
        ),
      ).join(' ');
      return (
        <path
          key={channel.key}
          stroke={channel.color}
          d={d}
          fill="none"
          strokeWidth="2"
          strokeDasharray={channel.dashed ? '5 3' : undefined}
        />
      );
    });
    return { low, high, paths };
  }, [channels, first, last, times, gapBefore]);
  if (!history) return null;
  const x = Number(((WIDTH * (times[index] - first)) / (last - first)).toFixed(3));
  return (
    <div>
      <div className="mb-1 flex flex-wrap justify-between text-xs text-token-muted">
        <span>Vertical force</span>
        <span>
          {Math.round(history.low)} to {Math.round(history.high)} N
        </span>
      </div>
      <svg
        className="block w-full rounded"
        role="img"
        aria-label="Vertical force history with current sample"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      >
        <rect width={WIDTH} height={HEIGHT} fill="#f6f9fa" />
        {history.paths}
        <line data-cursor="" stroke="#142f45" strokeWidth={1.5} x1={x} x2={x} y1={0} y2={HEIGHT} />
      </svg>
      <div className="mt-1 flex justify-between text-xs text-token-muted">
        <span>{first.toFixed(3)} s</span>
        <span>{last.toFixed(3)} s</span>
      </div>
    </div>
  );
}
