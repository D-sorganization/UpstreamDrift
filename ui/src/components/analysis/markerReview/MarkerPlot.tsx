import { useMemo, useState } from 'react';
import { formatMetric, type CandidatePreviewFrame } from '@/api/matchedSwings';
import { Select } from '@/components/ui/Select';
import { HEIGHT, WIDTH, markerFit, project, type Plane } from './markerFit';

type Pairs = ReturnType<typeof markerFit>['pairs'];
const signed = (m: number) => (m >= 0.000005 ? '+' : '') + formatMetric(m);
const planes: Plane[] = ['XY', 'XZ', 'YZ'];

function Diagram({ pairs, plane, focus }: { pairs: Pairs; plane: Plane; focus: string }) {
  const { point, scale } = useMemo(() => project(pairs, plane), [pairs, plane]);
  // Limit the scale bar to 80 SVG units. This is a per-frame projection.
  const bar = 10 ** Math.floor(Math.log10(80 / scale));
  return (
    <div className="rounded-lg bg-[#0c192a] p-2 text-white">
      <svg
        role="img"
        aria-label={`Target and model markers in the ${plane} plane. Focus on ${focus}.`}
        className="block w-full"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      >
        {[1, 2, 3, 4, 5].map((i) => (
          <g key={i} stroke="#24394d" strokeDasharray="2 5">
            <path d={`M${(WIDTH * i) / 6} 0 V${HEIGHT} M0 ${(HEIGHT * i) / 6} H${WIDTH}`} />
          </g>
        ))}
        <path d="M12 34 V12 H34" stroke="#89a6c1" fill="none" />
        <text x="40" y="17" fill="#c3d6e8" fontSize={13}>
          {plane[0]} →
        </text>
        <text x="5" y="51" fill="#c3d6e8" fontSize={13}>
          {plane[1]} ↑
        </text>
        {[...pairs]
          .sort((a, b) => Number(a.name === focus) - Number(b.name === focus))
          .map((pair) => {
            const [x, y] = point(pair.target);
            const [u, v] = point(pair.model);
            const active = pair.name === focus;
            return (
              <g key={pair.name} opacity={active ? 1 : 0.55}>
                <title>
                  {pair.name} · {formatMetric(pair.distance)}
                </title>
                {active && (
                  <circle cx={u} cy={v} r={13} fill="none" stroke="white" strokeDasharray="3 3" />
                )}
                <line
                  x1={x}
                  y1={y}
                  x2={u}
                  y2={v}
                  stroke={active ? 'white' : '#9eabbf'}
                  strokeWidth={active ? 2 : 1}
                />
                <circle cx={x} cy={y} r={active ? 7 : 5} stroke="#63e1cc" strokeWidth={2} fill="none" />
                <rect x={u - 3} y={v - 3} width={6} height={6} fill="#ffba6a" />
              </g>
            );
          })}
        <path d={`M8 ${HEIGHT - 12}h${bar * scale}`} stroke="white" strokeWidth={2} />
        <text x={14 + bar * scale} y={HEIGHT - 7} fill="white" fontSize={12}>
          {Number((bar * 1000).toPrecision(3))} mm
        </text>
      </svg>
      <div className="flex flex-wrap justify-center gap-4 text-xs">
        <span className="text-[#63e1cc]">○ Target</span>
        <span className="text-[#ffba6a]">■ Model</span>
        <span>Scale Fits Frame</span>
      </div>
    </div>
  );
}

export function MarkerPlot({ frame }: { frame: CandidatePreviewFrame }) {
  const { pairs, rms } = useMemo(() => markerFit(frame.joints, frame.target_markers ?? []), [frame]);
  const [plane, setPlane] = useState<Plane>('XZ');
  const [name, setName] = useState('');
  if (!frame.target_markers?.length) return null;
  if (!pairs.length) return <p className="text-sm">No valid marker pairs in this frame.</p>;
  const selected = pairs.find((pair) => pair.name === name);
  const focus = name ? selected : pairs[0];
  const peak = pairs[0].distance;

  return (
    <section aria-label="Frame Fit" className="mt-3 space-y-3 text-sm text-token-text tabular-nums">
      <div className="flex flex-wrap justify-between gap-2">
        <h4 className="font-semibold">3D Fit Error</h4>
        <span>
          {pairs.length} / {frame.joints.length} Paired
        </span>
        <span>
          RMS <strong>{formatMetric(rms)}</strong>
        </span>
      </div>
      <div className="flex flex-wrap gap-2">
        <label className="flex flex-col gap-1">
          Projection
          <Select value={plane} onChange={(e) => setPlane(e.target.value as Plane)}>
            {planes.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </Select>
        </label>
        <label className="flex min-w-0 flex-1 flex-col gap-1">
          Focus Marker
          <Select
            className="min-w-0"
            value={focus?.name ?? name}
            onChange={(e) => setName(e.target.value)}
          >
            {name && !selected && <option value={name}>{name} · Unavailable</option>}
            {pairs.map((pair) => (
              <option key={pair.name} value={pair.name}>
                {pair.name}
              </option>
            ))}
          </Select>
        </label>
      </div>
      <Diagram pairs={pairs} plane={plane} focus={focus?.name ?? name} />
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span>Model − Target</span>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={!name}
            onChange={(e) => setName(e.target.checked ? '' : pairs[0].name)}
          />
          Follow Largest
        </label>
      </div>
      {focus ? (
        <dl className="grid grid-cols-3 gap-1">
          {focus.delta.map((value, i) => (
            <div key={i} className="rounded bg-surface-raised p-2 wrap-anywhere">
              <dt className="text-xs text-token-muted">{'XYZ'[i]}</dt>
              <dd>{signed(value)}</dd>
            </div>
          ))}
        </dl>
      ) : (
        <p role="status">Selected marker unavailable in this frame.</p>
      )}
      <details open>
        <summary className="cursor-pointer">Marker Distances</summary>
        <ol className="max-h-44 overflow-y-auto">
          {pairs.map((pair) => (
            <li key={pair.name} className="py-1">
              <div className="flex justify-between gap-2 text-xs">
                <span className="wrap-anywhere">{pair.name}</span>
                <span className="shrink-0">{formatMetric(pair.distance)}</span>
              </div>
              <div className="mt-1 h-1 rounded bg-surface-raised">
                <div
                  className="h-full rounded bg-[var(--sidekick-color-focus)]"
                  style={{ width: `${peak ? 100 * (pair.distance / peak) : 0}%` }}
                />
              </div>
            </li>
          ))}
        </ol>
      </details>
      <p className="text-xs text-token-muted">
        Distances and RMS use all three axes. Bars scale to the largest distance in this frame. Fit
        describes how closely the model follows the target. It does not grade a swing.
      </p>
    </section>
  );
}
