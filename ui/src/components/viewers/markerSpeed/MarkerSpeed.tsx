import { memo, useMemo, useState } from "react";
import { formatQuantity, loadUnitSystem, type UnitSystem } from "@/utils/units";
import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import { fitToScene, type KinematicsDocument } from "../kinematicsDocument";
import { profile, speedBins } from "./profile";

type Props = {
  data: KinematicsDocument;
  frame: number;
  start: number;
  end: number;
  seek: (frame: number) => void;
};

function prepare(data: KinematicsDocument, joint: number, start: number, end: number) {
  const values = profile(data, joint, start, end);
  const place = fitToScene(data);
  const points = data.frames.slice(start, end + 1).map((frame) => {
    const [x, up, side] = place(frame[joint]);
    return [180 + 218 * x, 224 - 218 * up, 180 + 218 * side];
  });
  return { ...values, points, bins: speedBins(values.speeds) };
}

type Profile = ReturnType<typeof prepare>;
const COLORS = ["#7868bd", "#4895cc", "#27c1bd", "#89d780", "#ffe26e"];

function color(ratio: number) {
  return COLORS[Math.min(COLORS.length - 1, Math.floor(COLORS.length * ratio))];
}

const Segments = memo(function Segments({ path, axis }: { path: Profile; axis: 0 | 2 }) {
  return (
    <g strokeWidth={4} strokeLinecap="round">
      {path.bins.map(({ index, speed }) => {
        const a = path.points[index];
        const b = path.points[index + 1];
        return <line key={index} x1={a[axis]} y1={a[1]} x2={b[axis]} y2={b[1]}
          stroke={color(path.peak ? speed / path.peak : 0)} />;
      })}
    </g>
  );
});

const Strip = memo(function Strip({ path }: { path: Profile }) {
  const width = 720 / path.speeds.length;
  return (
    <g>
      {path.bins.map(({ speed, start, end }) => {
        const ratio = path.peak ? speed / path.peak : 0;
        return <rect key={start} x={width * start} width={(end - start) * width}
          y={91 - 84 * ratio} height={1 + 84 * ratio} fill={color(ratio)} />;
      })}
    </g>
  );
});

function Inspect({ data, frame, start, end, seek }: Props) {
  const [selection, choose] = useState({ data, marker: 0 });
  if (selection.data !== data) choose({ data, marker: 0 });
  const marker = selection.data === data ? selection.marker : 0;
  const [axis, change] = useState<0 | 2>(0);
  const [units, convert] = useState<UnitSystem>(loadUnitSystem);
  const path = useMemo(() => {
    try {
      return prepare(data, marker, start, end);
    } catch (cause) {
      return (cause as Error).message;
    }
  }, [data, marker, start, end]);
  const speed = (value: number) => formatQuantity(value, "speed", units, 2);
  const select = (
    <div className="grid gap-2 sm:grid-cols-3">
      <label className="min-w-0">
        Speed Marker
        <Select className="block w-full" value={marker} onChange={(e) => choose({ data, marker: Number(e.target.value) })}>
          {data.joints.map(({ name }, i) => <option key={name} value={i}>{name}</option>)}
        </Select>
      </label>
      <label>
        Path Axis
        <Select className="block w-full" value={axis} onChange={(e) => change(e.target.value === "2" ? 2 : 0)}>
          <option value={0}>+X</option><option value={2}>{data.up_axis === "z" ? "−Y" : "+Z"}</option>
        </Select>
      </label>
      <label>
        Speed Units
        <Select className="block w-full" value={units}
          onChange={(e) => convert(e.target.value === "imperial" ? "imperial" : "metric")}>
          <option value="metric">m/s</option><option value="imperial">mph</option>
        </Select>
      </label>
    </div>
  );
  if (typeof path === "string") return <>{select}<p role="alert">{path}</p></>;
  const index = frame - start;
  const point = path.points[index];
  const previous = path.points[index - 1];
  const cursor = index / path.speeds.length * 720;
  return (
    <section aria-label="Recorded Marker Speed" className="mt-2 min-w-0 space-y-3 tabular-nums">
      {select}
      <div className="rounded-lg bg-[#0d2234] p-3 text-white">
        <div className="flex flex-wrap justify-between gap-2">
          <strong>{previous ? `Frames ${frame}–${frame + 1} · ${speed(path.speeds[index - 1])}`
            : "No preceding interval"}</strong>
          <span>{data.frame_rate_hz} Hz · Up +{data.up_axis.toUpperCase()}</span>
        </div>
        <svg className="mx-auto block w-full max-w-md" viewBox="0 0 360 244" role="img"
          aria-label={data.joints[marker].name + " trajectory colored by recorded 3D interval speed"}>
          <Segments path={path} axis={axis} />
          {previous && <line x1={previous[axis]} x2={point[axis]} y1={previous[1]} y2={point[1]}
            stroke="white" strokeWidth={2} />}
          <circle cx={point[axis]} cy={point[1]} r={7} fill="#0d2234" stroke="white" strokeWidth={2.5} />
        </svg>
        <div className="flex flex-wrap items-center justify-center gap-2 text-xs">
          <span>{speed(0)}</span>
          <span aria-hidden="true" className="flex">{COLORS.map((tone) =>
            <span key={tone} className="h-2 w-5" style={{ backgroundColor: tone }} />)}</span>
          <span>{speed(path.peak)}</span>
        </div>
        <svg className="mt-2 block h-20 w-full" role="img" aria-label="Interval speeds in time order"
          viewBox="0 0 720 96" preserveAspectRatio="none">
          <Strip path={path} />
          <line x1={cursor} x2={cursor} y1={0} y2={96} stroke="white" strokeWidth={4} />
        </svg>
        <input type="range" aria-label="Path Frame" className="sidekick-focus-ring h-11 w-full"
          min={start} max={end} value={frame} aria-valuetext={"Frame " + (frame + 1)}
          onChange={(e) => seek(Number(e.target.value))} />
        <div className="flex flex-wrap justify-between text-xs">
          <span>Frame {start + 1}</span><span>Frame {end + 1}</span>
        </div>
      </div>
      <div className="flex flex-wrap justify-between gap-2">
        <span>Path {formatQuantity(path.total, "distance", units, 3)}</span>
        <span>Mean {speed(path.mean)}</span>
        <span>Fastest {speed(path.peak)} · {path.ties} {path.ties === 1 ? "interval" : "intervals"}</span>
      </div>
      <Button variant="secondary" onClick={() => seek(path.firstPeak)}>Go to Fastest Interval</Button>
      {path.bins.length < path.speeds.length &&
        <p>Only the fastest chord per time bin is drawn. The cursor and summary use all samples.</p>}
      <p className="text-xs">Speed uses the straight 3D distance between consecutive recorded positions
        and the declared sample rate. Verify the clock. Noise and low frame rates can distort the peak.
        This measurement cannot establish contact or instantaneous club speed.</p>
    </section>
  );
}

export function MarkerSpeed(props: Props) {
  const [open, toggle] = useState(false);
  return (
    <div className="mt-2">
      <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>
        Marker Speed
      </Button>
      {open && <Inspect {...props} />}
    </div>
  );
}
