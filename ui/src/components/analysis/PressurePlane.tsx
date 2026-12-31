import { trailPaths, type Channel, type Plane, type PressureClock } from './pressureReplay';

interface PlaneProps {
  plane: Plane;
  channels: Channel[];
  index: number;
  history: number;
  clock: PressureClock;
}

/** A metric grid at 1, 2, or 5 times a power of ten, identical on both axes. */
function gridSpacing(span: number): number {
  const ideal = span / 8;
  const base = 10 ** Math.floor(Math.log10(ideal));
  return base * ([1, 2, 5, 10].find((step) => step * base >= ideal) ?? 10);
}

function ticks([low, high]: [number, number], step: number): number[] {
  const start = Math.ceil(low / step);
  return Array.from(
    { length: Math.max(0, Math.floor(high / step) - start + 1) },
    (_, i) => (start + i) * step,
  );
}

function Pointer({ channel, plane, index }: { channel: Channel; plane: Plane; index: number }) {
  const x = channel.x[index],
    y = channel.y[index];
  if (y === null || !Number.isFinite(x) || !Number.isFinite(y)) return null;
  return (
    <g
      transform={`translate(${plane.x(x)} ${plane.y(y)})`}
      stroke="#142f45"
      strokeWidth="1.5"
      fill={channel.color}
    >
      <title>
        {channel.label} at {Math.round(x * 1000)}, {Math.round(y * 1000)} mm
      </title>
      {channel.key === 'net' ? (
        <rect width={12} height={12} x={-6} y={-6} transform="rotate(45)" />
      ) : (
        <circle r={6} />
      )}
    </g>
  );
}

/** Reuse the same viewport on every frame and keep the map unchanged when switching source. */
export function PressurePlane({ plane, channels, index, history, clock }: PlaneProps) {
  const step = gridSpacing(plane.xr[1] - plane.xr[0]);
  const { width, height } = plane;
  return (
    <>
      <svg
        className="block w-full rounded"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Centre of pressure on the ground plane"
      >
        <rect width={width} height={height} fill="#f6f9fa" />
        <g stroke="#ccd9de" strokeWidth={0.9}>
          {ticks(plane.xr, step).map((x) => (
            <line key={x} x1={plane.x(x)} x2={plane.x(x)} y1={0} y2={height} />
          ))}
          {ticks(plane.yr, step).map((y) => (
            <line key={y} x1={0} x2={width} y1={plane.y(y)} y2={plane.y(y)} />
          ))}
        </g>
        {history > 0 &&
          channels.map((channel) => (
            <path
              key={channel.key}
              d={trailPaths(channel, plane, clock, index, history).join(' ')}
              fill="none"
              stroke={channel.color}
              strokeDasharray={channel.dashed ? '5 3' : undefined}
              strokeWidth="3"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}
        {channels.map((channel) => (
          <Pointer key={channel.key} channel={channel} plane={plane} index={index} />
        ))}
      </svg>
      <p className="mt-1 text-xs text-token-muted">
        World X → · Y ↑ · {Number((step * 1000).toPrecision(4))} mm per square
      </p>
    </>
  );
}

export function PressureReadings({ channels, index }: { channels: Channel[]; index: number }) {
  return (
    <div className="space-y-2 tabular-nums">
      {channels.map((channel) => {
        const { key, label, color } = channel;
        const x = channel.x[index],
          y = channel.y[index],
          force = channel.load[index];
        return (
          <div className="min-w-0 rounded bg-surface p-2" key={key}>
            <div className="flex flex-wrap items-center justify-between gap-1">
              <span className="break-words">
                <span aria-hidden="true" style={{ color }}>
                  {key === 'net' ? '◆' : '●'}
                </span>{' '}
                {label}
              </span>
              <b>{force === null ? 'Load unavailable' : Math.round(force) + ' N'}</b>
            </div>
            <p className="text-xs text-token-muted">
              {Number.isFinite(x) && y !== null && Number.isFinite(y)
                ? `X ${Math.round(x * 1000)} · Y ${Math.round(y * 1000)} mm`
                : 'No position'}
            </p>
          </div>
        );
      })}
    </div>
  );
}
