import { Fragment, memo } from 'react';
import { colors } from './palette';
import { angleSeries, atTime, type Reading, type Unit } from './series';

interface Chart {
  poses: Reading[];
  keys: string[];
  unit: Unit;
  current: number;
  pin: number;
  band: [number, number] | null;
  select: (index: number) => void;
}

const y = (rad: number) => 100 * (1 - rad / Math.PI) + '%';

function position(poses: Reading[], time: number) {
  const duration = poses[poses.length - 1].timestamp - poses[0].timestamp;
  return (duration === 0 ? 50 : (100 * (time - poses[0].timestamp)) / duration) + '%';
}

/** Keep the sample geometry stable while only the cursor is moving. */
const Trace = memo(function Trace({
  poses,
  name,
  order,
}: {
  poses: Reading[];
  name: string;
  order: number;
}) {
  return (
    <g stroke={colors[order]} strokeWidth={1.75} strokeLinecap="round" fill={colors[order]}>
      {angleSeries(poses, name).map((run) =>
        run.map((point, i) => {
          const last = run[i - 1];
          const x = position(poses, point.time);
          return (
            <Fragment key={point.index}>
              {last && (
                <line
                  x1={position(poses, last.time)}
                  x2={x}
                  y1={y(last.rad)}
                  y2={y(point.rad)}
                  strokeDasharray={order ? '4 4' : undefined}
                />
              )}
              <circle cx={x} cy={y(point.rad)} r={run.length === 1 ? 3 : 1.75} stroke="none" />
            </Fragment>
          );
        }),
      )}
    </g>
  );
});

export function AnglePlot({ poses, keys, unit, current, pin, band, select }: Chart) {
  const first = poses[0].timestamp,
    last = poses[poses.length - 1].timestamp;
  const time = poses[current].timestamp;
  const jumps: Record<string, number> = {
    Home: 0,
    End: poses.length - 1,
    ArrowLeft: current - 1,
    ArrowDown: current - 1,
    ArrowRight: current + 1,
    ArrowUp: current + 1,
  };
  const ticks = [180, 135, 90, 45, 0];
  return (
    <div className="grid min-w-0 grid-cols-[2.5rem_minmax(0,1fr)] gap-x-2 rounded-lg border border-token-border bg-canvas px-2 pt-4 pb-2 text-xs tabular-nums">
      <div className="relative text-right text-token-muted">
        {ticks.map((t) => (
          <div key={t} className="absolute right-0" style={{ top: y((t * Math.PI) / 180) }}>
            <span className="block -translate-y-1/2">
              {unit === 'deg' ? t + '°' : ((t * Math.PI) / 180).toFixed(2)}
            </span>
          </div>
        ))}
      </div>
      <div className="relative mr-2 h-40 min-w-0 rounded-sm focus-within:ring-2 focus-within:ring-primary sm:h-52">
        <svg aria-hidden="true" className="absolute inset-0 h-full w-full overflow-visible">
          {ticks.map((t) => (
            <line
              key={t}
              x1="0"
              x2="100%"
              y1={y((t * Math.PI) / 180)}
              y2={y((t * Math.PI) / 180)}
              stroke="currentColor"
              opacity=".18"
            />
          ))}
          {band && (
            <rect
              data-testid="guide-band"
              width="100%"
              y={y(band[1])}
              height={(100 * (band[1] - band[0])) / Math.PI + '%'}
              fill="var(--sidekick-color-success)"
              opacity=".18"
            />
          )}
          <line
            x1={position(poses, poses[pin].timestamp)}
            x2={position(poses, poses[pin].timestamp)}
            y1="0"
            y2="100%"
            stroke="currentColor"
            strokeDasharray="3 4"
            opacity=".65"
          />
          {keys.map((name, i) => (
            <Trace key={name} poses={poses} name={name} order={i} />
          ))}
          <line
            x1={position(poses, time)}
            x2={position(poses, time)}
            y1="0"
            y2="100%"
            stroke="currentColor"
            strokeWidth="1.75"
          />
        </svg>
        <input
          type="range"
          min={first}
          max={last}
          step="any"
          value={time}
          aria-label="Angle sample"
          aria-valuetext={'Pose ' + (current + 1) + ' at ' + time.toFixed(3) + ' seconds'}
          className="absolute inset-y-0 -left-2 h-full w-[calc(100%+1rem)] cursor-crosshair opacity-0"
          onChange={(e) => select(atTime(poses, e.target.valueAsNumber))}
          onKeyDown={(e) => {
            const i = jumps[e.key];
            if (Number.isInteger(i)) {
              e.preventDefault();
              if (i >= 0 && i < poses.length) select(i);
            }
          }}
        />
      </div>
      <div className="col-start-2 mr-2 mt-2 flex flex-wrap justify-between gap-1 text-token-muted">
        <span>{first.toFixed(3)} s</span>
        <span>{last.toFixed(3)} s</span>
      </div>
    </div>
  );
}
