import { useMemo } from 'react';
import { coordinates, recent, trail, viewRadius, type Moment, type Plane } from './paths';

const inks = ['#54dfd0', '#ffb36b'];
const captures = ['A · Reference', 'B · Player'];
const show = (v: number) => String(Number(v.toPrecision(5)));

export function Reading({ point, source, i }: { point: Moment | null; source: string; i: number }) {
  const xyz = point?.xyz;
  return (
    <section className="min-w-0 rounded-lg border border-token-border bg-surface p-2 tabular-nums">
      <p className="font-semibold">
        {i === 0 ? '●' : '◆'} {captures[i]}
      </p>
      <p className="text-xs">{source}</p>
      {!point ? (
        <p>No recent sample in window</p>
      ) : (
        <>
          <p>
            {xyz ? 'Sample ' : 'Gap at sample '}
            {point.index} · {show(point.ms)} ms
          </p>
          {point.value !== null && <p>From event · {show(point.value)} m</p>}
          {xyz && (
            <p>
              X {show(xyz[0])} · Y {show(xyz[1])} · Z {show(xyz[2])} m
            </p>
          )}
        </>
      )}
    </section>
  );
}

export function PathPlot({
  tracks,
  plane,
  limit,
  cursor,
  samples,
  tail,
}: {
  tracks: Moment[][];
  plane: Plane;
  limit: number;
  cursor: number;
  samples: (Moment | null)[];
  tail: number;
}) {
  const { radius, paths } = useMemo(() => {
    const radius = viewRadius(tracks, plane);
    return { radius, paths: tracks.map((line) => trail(line, plane, radius, limit)) };
  }, [tracks, plane, limit]);

  return (
    <div className="space-y-2">
      <div className="rounded-lg bg-[#101c2b] p-1 text-white">
        <svg
          className="mx-auto block max-h-[48dvh] w-full"
          viewBox="0 0 400 400"
          role="img"
          aria-label={
            plane + ' paths · each axis extends ' + show(radius) + ' metres from the event'
          }
        >
          <g fill="none" stroke="currentColor" opacity=".23">
            <rect x="30" y="30" width="340" height="340" />
            <path d="M115 30V370 M285 30V370 M30 115H370 M30 285H370" strokeDasharray="3 6" />
          </g>
          <path d="M30 200H370 M200 30V370" opacity=".55" stroke="currentColor" fill="none" />
          <g fill="currentColor" textAnchor="middle" fontSize={16}>
            <text x={200} y={21}>
              +{plane[1]}
            </text>
            <text x={200} y={391}>
              −{plane[1]}
            </text>
            <text x={15} y={205}>
              −{plane[0]}
            </text>
            <text x={385} y={205}>
              +{plane[0]}
            </text>
          </g>
          <g fill="none" strokeLinecap="round" strokeLinejoin="round">
            {paths.map((d, i) => (
              <path key={i} d={d} stroke={inks[i]} strokeWidth={i === 0 ? 5 : 2.5} opacity=".85" />
            ))}
            <circle cx={200} cy={200} r={13} stroke="currentColor" strokeDasharray="3 4" />
          </g>
          {tracks.map((line, i) =>
            recent(line, cursor, limit, tail).map((p) => {
              const [cx, cy] = coordinates(p.xyz!, plane, radius);
              return (
                <circle
                  key={p.index}
                  data-trail={i}
                  cx={cx}
                  cy={cy}
                  r={i === 0 ? 6 : 4}
                  fill={inks[i]}
                  opacity={0.12 + 0.68 * (1 - (cursor - p.ms) / tail)}
                />
              );
            }),
          )}
          {samples.map((p, i) => {
            if (!p?.xyz) return null;
            const [x, y] = coordinates(p.xyz, plane, radius);
            return (
              <g
                key={i}
                transform={'translate(' + x + ' ' + y + ')'}
                stroke="black"
                strokeWidth={1.5}
                fill={inks[i]}
              >
                {i === 0 ? <circle r={10} /> : <path d="M0 -8 L8 0 L0 8 L-8 0 Z" />}
              </g>
            );
          })}
        </svg>
        <p className="text-center text-xs">Each axis ±{show(radius)} m · centre = event</p>
        <p className="flex flex-wrap justify-center gap-x-4">
          <span style={{ color: inks[0] }}>● A · wide</span>
          <span style={{ color: inks[1] }}>◆ B · narrow</span>
        </p>
      </div>
    </div>
  );
}
