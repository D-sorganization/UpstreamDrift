import { useId, useMemo, useState } from 'react';
import { Button } from '../../ui/Button';
import { Select } from '../../ui/Select';
import type { KinematicsDocument, Point } from '../kinematicsDocument';
import { scenePoints } from '../playback';
import { alignment, clipFit } from './projection';

interface Props {
  data: KinematicsDocument;
  frame: number;
  position: number;
}

type Drawing = {
  points: Point[];
  reference: Point[] | null;
  focus: number;
  parents: number[];
  axis: 0 | 1;
  pitch: number;
  tick: number;
  status: string;
};

function Pose({ points, focus, parents, axis, ghost = false }: Pick<Drawing, 'points' | 'focus' | 'parents' | 'axis'> & { ghost?: boolean }) {
  const lines = points.map((p, index) => {
    const parent = points[parents[index]];
    return parent ? `M${parent[axis]},${parent[2]}L${p[axis]},${p[2]}` : '';
  });
  const selected = points[focus];
  return (
    <g stroke={ghost ? '#ffbf72' : '#c7e9ff'} strokeWidth={2.5} fill={ghost ? 'none' : '#172c42'}>
      <path d={lines.join('')} strokeLinejoin="round" strokeDasharray={ghost ? '6 5' : undefined} fill="none" />
      {points.map((p, index) => (
        <circle key={index} cx={p[axis]} cy={p[2]} r={ghost ? 4 : 3} />
      ))}
      <circle cx={selected[axis]} cy={selected[2]} r={ghost ? 10 : 7}
        stroke={ghost ? '#ffbf72' : '#51f1cd'} fill={ghost ? 'none' : '#0c4944'} strokeWidth={3} />
    </g>
  );
}

function Panel({ points, reference, focus, parents, axis, pitch, tick, status }: Drawing) {
  const grid = useId();
  const title = axis === 0 ? 'Face-On' : 'Down the Line';
  const selected = points[focus];
  const pinned = reference?.[focus];
  const pose = { axis, focus, parents };
  return (
    <figure className="min-w-0 overflow-hidden rounded-lg border border-token-border bg-slate-950 text-slate-100">
      <figcaption className="flex flex-wrap items-center justify-between gap-x-2 px-3 pt-2">
        <strong>{title}</strong>
        <span className="text-xs text-slate-300">{axis === 0 ? 'Target' : 'Right of Aim'} →</span>
      </figcaption>
      <svg role="img" aria-label={`${title} · ${status}`} viewBox="0 0 400 320" className="block max-h-[44dvh] w-full">
        <defs>
          <pattern id={grid} patternUnits="userSpaceOnUse" width={pitch} height={pitch} x={200} y={160}>
            <path d={`M0 ${pitch}V0H${pitch}`} stroke="#263950" fill="none" strokeWidth={1.5} />
          </pattern>
        </defs>
        <rect width={400} height={320} fill={`url(#${grid})`} />
        <path d={`M0 ${selected[2]}H400M${selected[axis]} 0V320`} stroke="#51f1cd" opacity={0.4} strokeDasharray="4 4" />
        {reference && <Pose {...pose} points={reference} ghost />}
        {pinned && <line x1={pinned[axis]} y1={pinned[2]} x2={selected[axis]} y2={selected[2]} stroke="#51f1cd" strokeWidth={2} />}
        <Pose {...pose} points={points} />
        <path d={`M15 304v8m0 -4h${pitch}m0 -4v8`} stroke="#9caec3" strokeWidth={2} />
        <text x={24 + pitch} y={313} fontSize={15} fill="#bdcfe3">{Number(tick.toPrecision(2))} m</text>
      </svg>
    </figure>
  );
}

function signed(n: number) {
  const absolute = Math.abs(n).toFixed(3);
  return (Number(absolute) === 0 ? '' : n < 0 ? '−' : '+') + absolute + ' m';
}

function initial(data: KinematicsDocument) {
  return { data, focus: 0, degrees: 0, pin: null as number | null };
}

export function PairedView({ data, frame, position }: Props) {
  const [settings, set] = useState(() => initial(data));
  if (settings.data !== data) set(initial(data));
  const { focus, degrees, pin } = settings.data === data ? settings : initial(data);
  const orient = useMemo(() => alignment(data.up_axis, degrees), [data.up_axis, degrees]);
  const fit = useMemo(() => clipFit(data.frames, orient), [data, orient]);
  const parents = useMemo(() => {
    const index = new Map(data.joints.map(({ name }, i) => [name, i]));
    return data.joints.map(({ parent }) => parent === null ? -1 : index.get(parent) ?? -1);
  }, [data]);
  const reference = useMemo(() => pin === null || !fit ? null : data.frames[pin].map(fit.screen), [data, pin, fit]);
  if (!fit) return <p role="alert">Clip coordinates exceed the paired view range.</p>;
  const exact = position === frame;
  const status = exact ? `Frame ${frame + 1}` : `Between Frames ${frame + 1} and ${frame + 2}`;
  const points = scenePoints(data.frames, position).map(fit.screen);
  const drawing = { points, reference, focus, parents, pitch: fit.tick * fit.scale, tick: fit.tick, status };
  const start = pin === null ? null : orient(data.frames[pin][focus]);
  const current = orient(data.frames[frame][focus]);

  return (
    <section aria-label="Paired Projections" className="space-y-3">
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex min-w-0 flex-1 basis-36 flex-col gap-1">
          Focus Joint
          <Select value={focus} onChange={(e) => set({ ...settings, focus: Number(e.target.value) })}>
            {data.joints.map(({ name }, i) => <option value={i} key={name}>{name}</option>)}
          </Select>
        </label>
        <label className="flex min-w-0 flex-1 basis-44 flex-col">
          <span>Target Direction · {degrees}°</span>
          <input aria-label="Target Direction" type="range" min={-180} max={180} value={degrees}
            className="min-h-11 w-full" onChange={(e) => set({ ...settings, degrees: Number(e.target.value) })} />
        </label>
        <Button variant="secondary" onClick={() => set({ ...settings, degrees: 0 })}>Reset Aim</Button>
      </div>
      <p className="text-xs text-token-muted">
        Align the target manually. 0° follows +X. +90° follows {data.up_axis === 'z' ? '+Y' : '−Z'}.
        Both views use {data.up_axis.toUpperCase()} up. These projections assume no ball position or handedness.
      </p>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,17rem),1fr))] gap-2">
        <Panel {...drawing} axis={0} />
        <Panel {...drawing} axis={1} />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button variant="secondary" disabled={!exact} disabledReason="Pause to pin a recorded frame"
          onClick={() => set({ ...settings, pin: frame })}>{pin === null ? 'Pin Pose' : 'Replace Pin'}</Button>
        {pin !== null && <Button variant="ghost" onClick={() => set({ ...settings, pin: null })}>Clear Reference</Button>}
        <span className="text-xs tabular-nums">{exact ? 'Recorded' : 'Interpolated'} · {status}</span>
      </div>
      {start && pin !== null && (
        <div className="rounded-lg bg-slate-950 p-3 text-slate-100">
          <p className="text-sm"><strong>{data.joints[focus].name}</strong> · <span className="text-orange-300">Dashed Pin {pin + 1}</span> → Recorded Frame {frame + 1}</p>
          <dl className="mt-2 flex flex-wrap justify-between gap-3">
            {['Downrange', 'Right of Aim', 'Up'].map((label, axis) => (
              <div key={label}><dt className="text-xs text-slate-300">{label}</dt>
                <dd className="text-base font-semibold text-teal-200 tabular-nums">{signed(current[axis] - start[axis])}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </section>
  );
}
