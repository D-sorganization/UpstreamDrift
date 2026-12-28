import { useMemo, useRef, useState } from "react";
import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import type { KinematicsDocument } from "../kinematicsDocument";
import { AnglePlot, type WindowProps } from "./AnglePlot";
import { angleTrace, degrees, type Triplet } from "./markerAngle";

type Props = WindowProps & { data: KinematicsDocument };
const labels = ["First Point", "Angle Vertex", "Second Point"];

function difference(value: number, reference: number) {
  const delta = value - reference;
  const amount = degrees(Math.abs(delta));
  return (amount === "0.0°" ? "" : delta < 0 ? "−" : "+") + amount;
}

function Gauge({ value, reference }: { value: number | null; reference: number | null }) {
  const point = (angle: number, radius: number) => {
    const a = angle * Math.PI / 180;
    return [100 + radius * Math.cos(a), 98 - radius * Math.sin(a)];
  };
  const spoke = (angle: number, pinned: boolean) => {
    const [x, y] = point(angle, 82);
    return <line x1={100} y1={98} x2={x} y2={y} strokeWidth={4} strokeLinecap="round"
      stroke={pinned ? "#ffbc62" : "#5ce9d8"} strokeDasharray={pinned ? "5 7" : undefined} />;
  };
  return <svg viewBox="0 0 200 110" className="w-36" aria-hidden="true">
    <path d="M18 98 A82 82 0 0 1 182 98" fill="none" stroke="#425a70" strokeWidth={4} />
    <path d="M100 98 H182" stroke="white" strokeWidth={3} />
    {value !== null && <>
      <path d={`M100 98 H158 A58 58 0 0 0 ${point(value, 58).join(" ")} Z`} fill="#5ce9d8" opacity={0.25} />
      {spoke(value, false)}
    </>}
    {reference !== null && spoke(reference, true)}
    <circle cx={100} cy={98} r={6} fill="white" />
  </svg>;
}

function Measure({ data, visible, ...range }: Props & { visible: boolean }) {
  const [markers, setMarkers] = useState<Triplet>([0, 1, 2]);
  const [bend, setBend] = useState(false);
  const [pin, setPin] = useState<number | null>(null);
  const pinButton = useRef<HTMLButtonElement>(null);
  const included = useMemo(() => angleTrace(data.frames, markers), [data, markers]);
  const values = useMemo(() => bend ? included.map(v => v === null ? null : 180 - v) : included, [included, bend]);
  if (!visible) return null;
  const now = values[range.frame];
  const reference = pin === null ? null : values[pin];
  function choose(index: number, marker: number) {
    // Swapping makes all permutations reachable even with only three markers.
    const next: Triplet = [...markers];
    const old = markers.indexOf(marker);
    if (old >= 0) next[old] = markers[index];
    next[index] = marker;
    setMarkers(next);
    setPin(null);
  }
  return <section aria-label="Recorded Marker Angle" className="mt-3 space-y-3">
    <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
      {labels.map((label, index) => <label className="grid min-w-0 gap-1" key={label}>
        {label}
        <Select className="min-w-0 w-full" value={markers[index]}
          onChange={e => choose(index, Number(e.target.value))}>
          {data.joints.map(({ name }, i) => <option key={name} value={i}>{name}</option>)}
        </Select>
      </label>)}
      <label className="grid min-w-0 gap-1">
        Angle Convention
        <Select className="min-w-0 w-full" value={bend ? "bend" : "inside"}
          onChange={e => setBend(e.target.value === "bend")}>
          <option value="inside">Included Angle</option>
          <option value="bend">Bend From Straight</option>
        </Select>
      </label>
    </div>
    <div className="rounded-lg bg-[#101c2b] p-3 text-white tabular-nums">
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <Gauge value={now} reference={reference} />
        <div className="mr-auto">
          <div>Frame {range.frame + 1} · Straight = {bend ? "0°" : "180°"}</div>
          <strong className="text-2xl">{now === null ? "Undefined" : degrees(now)}</strong>
          {pin !== null && reference !== null && <p className="text-[#ffbc62]">
            {now === null ? `Pinned ${degrees(reference)} at frame ${pin + 1}` :
              `${difference(now, reference)} from frame ${pin + 1}`}
          </p>}
        </div>
        <Button ref={pinButton} variant="secondary" aria-disabled={now === null || undefined}
          className="aria-disabled:cursor-not-allowed aria-disabled:opacity-50"
          onClick={() => { if (now !== null) setPin(range.frame); }}>Pin Angle</Button>
        {pin !== null && <Button variant="secondary" onClick={() => {
          setPin(null);
          pinButton.current?.focus(); // This button is about to disappear.
        }}>Clear Angle Pin</Button>}
      </div>
      <AnglePlot {...range} values={values} pin={pin} />
    </div>
    <p className="text-xs">Recorded 3D marker geometry. The dial shows the selected convention.
      Marker offsets can change the reading. Anatomical joint centres are unknown.
      A collapsed segment leaves a gap. Selecting a point already in use swaps the two points.</p>
  </section>;
}

/** Clip-local disclosure. Unmount stale selections before drawing a replacement clip. */
export function MarkerAnglePanel(props: Props) {
  const [tool, setTool] = useState<{ data: KinematicsDocument; open: boolean } | null>(null);
  const current = tool?.data === props.data ? tool : null;
  if (tool && !current) setTool(null);
  if (props.data.joints.length < 3) return null;
  const open = current?.open ?? false;
  return <div className="mt-3">
    <Button variant="secondary" aria-expanded={open}
      onClick={() => setTool({ data: props.data, open: !open })}>Marker Angle</Button>
    {current && <Measure {...props} visible={open} />}
  </div>;
}
