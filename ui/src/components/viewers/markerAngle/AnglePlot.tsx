import { degrees } from "./markerAngle";
import { useMemo } from "react";
import { Button } from "../../ui/Button";

export type WindowProps = {
  frame: number;
  start: number;
  end: number;
  seek: (frame: number) => void;
};

const y = (value: number) => 190 - value;

function series(values: (number | null)[], start: number, end: number) {
  const x = (index: number) => start === end ? 500 : 8 + (index - start) * 984 / (end - start);
  let min = Infinity, max = -Infinity, low = -1, high = -1;
  let path = "", gaps = 0, restart = true;
  for (let i = start; i <= end; i++) {
    const value = values[i];
    if (value === null) {
      gaps++;
      restart = true;
      continue;
    }
    if (value < min) { min = value; low = i; }
    if (value > max) { max = value; high = i; }
    path += (restart ? "M" : "L") + x(i).toFixed(2) + " " + y(value).toFixed(2);
    if (restart) path += "l0 0"; // A round cap for an isolated sample.
    restart = false;
  }
  return { x, low, high, path, gaps };
}

type Props = WindowProps & { values: (number | null)[]; pin: number | null };

/** The trace follows the same inclusive range as the viewer's recorded-frame control. */
export function AnglePlot({ values, frame, start, end, seek, pin }: Props) {
  const { x, low, high, path, gaps } = useMemo(() => series(values, start, end), [values, start, end]);
  const now = values[frame];
  const reference = pin === null ? null : values[pin];
  const jump = (index: number, label: string) => {
    const at = values[index];
    return <div className="flex flex-wrap items-center gap-2">
      {/* Arriving must not disable the pressed button, which would drop keyboard focus. */}
      <Button variant="secondary" disabled={index < 0 || start === end} aria-disabled={index === frame || undefined}
        className="aria-disabled:cursor-not-allowed aria-disabled:opacity-50"
        onClick={() => { if (index !== frame) seek(index); }}>Go to {label}</Button>
      {at != null && <span>F{index + 1} · {degrees(at)}</span>}
    </div>;
  };
  return <>
    <div className="grid grid-cols-[auto_1fr] gap-2">
      <div aria-hidden="true" className="flex flex-col justify-between text-right text-xs">
        <span>180°</span><span>90°</span><span>0°</span>
      </div>
      <svg viewBox="0 0 1000 200" preserveAspectRatio="none" className="h-36 w-full"
        role="img" aria-label={`Angle trace in degrees, frames ${start + 1} to ${end + 1}, ${gaps} undefined`}>
        {[0, 45, 90, 135, 180].map(tick =>
          <line key={tick} y1={y(tick)} y2={y(tick)} x2="1000" stroke="#334b60" />)}
        {reference !== null && <line x2="1000" y1={y(reference)} y2={y(reference)}
          stroke="#ffbc62" strokeDasharray="6 4" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
        <path d={path} fill="none" stroke="#5ce9d8" strokeWidth={3} strokeLinecap="round"
          strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
        <line x1={x(frame)} x2={x(frame)} y2="200" stroke="white" vectorEffect="non-scaling-stroke" />
        {now !== null && <rect x={x(frame) - 8} y={y(now) - 5} width={16} height={10} fill="white" />}
      </svg>
    </div>
    <div className="flex justify-between text-xs">
      <span>F{start + 1}</span><span>{gaps} undefined</span><span>F{end + 1}</span>
    </div>
    <div className="mt-3 flex flex-wrap justify-between gap-2">
      {jump(low, "Minimum")}{jump(high, "Maximum")}
    </div>
  </>;
}
