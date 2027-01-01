import { useId, useMemo, useRef, useState } from "react";
import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import type { KinematicsDocument, Point } from "../kinematicsDocument";
import { scenePoints } from "../playback";
import { fitPair, orientation } from "./projection";

export type DisplayPose = { points: readonly Point[]; arcLabel: string | null };
type Props = {
  data: KinematicsDocument;
  frame: number;
  position: number;
  displayPose?: DisplayPose;
  links?: KinematicsDocument["joints"];
};
type Pose = {
  points: Point[];
  parents: number[];
  joint: number;
  axis: 0 | 1;
  ghost?: boolean;
};

function Guides({ current, pinned, axis, spacing, grid }: {
  current: Point;
  pinned?: Point;
  axis: 0 | 1;
  spacing: number;
  grid: number;
}) {
  const x = current[axis];
  const y = current[2];
  return (
    <g aria-hidden="true" pointerEvents="none" fill="none">
      <path data-guide="cross" d={`M0 ${y}H400M${x} 0V320`} stroke="#51f1cd"
        opacity={0.55} strokeDasharray="4 4" />
      {pinned && <path data-guide="change" d={`M${pinned[axis]} ${pinned[2]}L${x} ${y}`}
        stroke="#51f1cd" strokeWidth={2.5} />}
      <path data-guide="scale" d={`M15 304v8m0 -4h${spacing}m0 -4v8`}
        stroke="#bdcfe3" strokeWidth={2} />
      <text x={24 + spacing} y={313} fontSize={15} fill="#ecffff">
        {Number(grid.toPrecision(3))} m
      </text>
    </g>
  );
}

function Skeleton({ points, parents, joint, axis, ghost }: Pose) {
  const focus = points[joint];
  return (
    <g stroke={ghost ? "#ffc770" : "#b3dbe5"} fill="none" strokeWidth={2.5}
      strokeDasharray={ghost ? "5 4" : undefined}>
      {points.map((point, i) => {
        const parent = points[parents[i]];
        return parent && <line key={i} x1={parent[axis]} y1={parent[2]}
          x2={point[axis]} y2={point[2]} />;
      })}
      {!ghost && points.map((point, i) =>
        <circle key={i} cx={point[axis]} cy={point[2]} r={3} fill="#163948" />)}
      <circle cx={focus[axis]} cy={focus[2]} r={ghost ? 10 : 7}
        stroke={ghost ? "#ffc770" : "#ecffff"} fill={ghost ? "none" : "#00a995"} />
    </g>
  );
}

function metres(value: number) {
  const magnitude = Math.abs(value).toFixed(3);
  if (magnitude === "0.000") return "0.000 m";
  return (value < 0 ? "−" : "+") + magnitude + " m";
}

const AXES = ["Along Target", "Across Target", "Up"];

export function PairedView({ data, frame, position, displayPose, links = data.joints }: Props) {
  const id = useId();
  const defaults = { data, joint: 0, angle: 0, left: false, guides: false, pin: null as number | null };
  const [settings, set] = useState(defaults);
  if (settings.data !== data) set(defaults);
  const { joint, angle, left, guides, pin } = settings.data === data ? settings : defaults;

  const project = useMemo(() => orientation(data.up_axis, angle), [data.up_axis, angle]);
  const { locate, scale } = useMemo(() => fitPair(data.frames, project, left),
    [data, project, left]);
  const pinButton = useRef<HTMLButtonElement>(null);
  const parents = useMemo(() => {
    const names = new Map(links.map(({ name }, index) => [name, index]));
    return links.map(({ parent }) => parent === null ? -1 : names.get(parent) ?? -1);
  }, [links]);
  const points = (displayPose?.points ?? scenePoints(data.frames, position)).map(locate);
  const pinned = pin === null ? null : data.frames[pin].map(locate);
  const reference = pin === null ? null : project(data.frames[pin][joint]);
  const recorded = project(data.frames[frame][joint]);
  const grid = 10 ** Math.ceil(Math.log10(15 / scale));
  const spacing = grid * scale;
  const status = position === frame ? "Recorded" : "Interpolated";

  return (
    <section aria-label="Paired Projections" className="min-w-0 space-y-3">
      <div className="flex flex-wrap items-end gap-3">
        <label className="min-w-0 flex-1 basis-40">
          Focus Joint
          <Select className="w-full" value={joint}
            onChange={(event) => set({ ...settings, joint: Number(event.target.value) })}>
            {data.joints.map(({ name }, index) =>
              <option key={name} value={index}>{name}</option>)}
          </Select>
        </label>
        <div className="min-w-0 grow basis-40">
          <label htmlFor={id}>Target Direction (°)</label>
          <span className="ml-2 font-bold tabular-nums">{angle}°</span>
          <input className="sidekick-focus-ring block h-11 w-full" id={id}
            type="range" min={-180} max={180} value={angle}
            onChange={(event) => set({ ...settings, angle: Number(event.target.value) })} />
        </div>
        <label className="flex min-h-11 items-center gap-2 px-1">
          <input type="checkbox" checked={left}
            onChange={() => set({ ...settings, left: !left })} />
          Left-Handed
        </label>
        <label className="flex min-h-11 items-center gap-2 px-1">
          <input type="checkbox" checked={guides}
            onChange={() => set({ ...settings, guides: !guides })} />
          Joint Guides
        </label>
        <Button ref={pinButton} variant="secondary" onClick={() => set({ ...settings, pin: frame })}>
          Pin Frame
        </Button>
        {pin !== null && <Button variant="secondary" onClick={() => {
          set({ ...settings, pin: null });
          pinButton.current?.focus(); // This button is about to disappear.
        }}>
          Clear Pin
        </Button>}
      </div>
      <p className="text-xs">
        Align to the target manually. 0° follows +X and +90° follows {data.up_axis === "z" ? "+Y" : "−Z"}.
        Across points along target × up. Face-On shows the front of a right-handed golfer until
        Left-Handed is set. No ball or handedness inferred.
      </p>
      <div className="grid gap-2 md:grid-cols-2">
        {([0, 1] as const).map((axis) => {
          const title = axis === 0 ? "Face-On" : "Down the Line";
          const pattern = id + "-grid-" + axis;
          return (
            <figure key={axis} className="min-w-0 rounded-lg bg-[#0d2331] text-white">
              <figcaption className="flex flex-wrap justify-between gap-1 p-2 text-xs">
                <strong>{title}</strong><span>{left && axis === 0 ? `← ${AXES[axis]} +` : `+ ${AXES[axis]} →`}</span>
              </figcaption>
              <svg viewBox="0 0 400 320" className="block max-h-[44dvh] w-full"
                role="img" aria-label={title + " · " + data.joints[joint].name}>
                <defs>
                  <pattern id={pattern} width={spacing} height={spacing} patternUnits="userSpaceOnUse">
                    <path d={`M0 ${spacing}V0H${spacing}`} fill="none" stroke="#35515e" />
                  </pattern>
                </defs>
                <rect width={400} height={320} fill={`url(#${pattern})`} />
                {guides && <Guides current={points[joint]} pinned={pinned?.[joint]} axis={axis}
                  spacing={spacing} grid={grid} />}
                {pinned && <Skeleton points={pinned} parents={parents} axis={axis} joint={joint} ghost />}
                <Skeleton points={points} parents={parents} axis={axis} joint={joint} />
              </svg>
            </figure>
          );
        })}
      </div>
      <p className="text-xs">
        {status}{displayPose?.arcLabel && ` · ${displayPose.arcLabel}`} · Frame {frame + 1}
        {position === frame ? "" : " → " + (frame + 2)}
        {" · Grid "}{Number(grid.toPrecision(3))} m{pinned && " · Dashed outline shows the pinned pose"}
      </p>
      {guides && <p className="text-xs">
        Crosshairs follow the displayed marker. The line from its pin shows the projected change
        in position. The scale bar spans one grid interval. Read measured changes below when pinned.
      </p>}
      {reference && <>
        <p className="font-semibold">
          {data.joints[joint].name} · Recorded Frame {frame + 1} minus Frame {Number(pin) + 1}
        </p>
        <dl className="grid gap-2 sm:grid-cols-3">
          {AXES.map((axis, i) => (
            <div key={axis} className="rounded border border-token-border p-2">
              <dt className="text-xs">{axis}</dt>
              <dd className="text-lg font-semibold tabular-nums">{metres(recorded[i] - reference[i])}</dd>
            </div>
          ))}
        </dl>
      </>}
    </section>
  );
}
