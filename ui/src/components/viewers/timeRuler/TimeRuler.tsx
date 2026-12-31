import { useMemo, useState, type ReactNode } from "react";
import { Button } from "../../ui/Button";
import type { KinematicsDocument } from "../kinematicsDocument";
import { clock, offsetText } from "./clock";

type Props = {
  data: KinematicsDocument;
  start: number;
  end: number;
  frame: number;
  seek: (frame: number) => void;
  children: ReactNode;
};

type Scale = ReturnType<typeof clock>;

function Graduations({ scale, frame, start, end, zero }: {
  scale: Scale;
  frame: number;
  start: number;
  end: number;
  zero: number;
}) {
  const inside = start <= zero && zero <= end;
  const cursor = scale.percent(frame) + "%";
  return (
    <div className="space-y-1 pb-2 text-xs tabular-nums">
      <svg className="block h-5 w-full rounded bg-[#102c3a]" aria-hidden="true">
        <rect width={cursor} height="100%" fill="#185761" />
        {scale.ticks.map((index) => {
          const x = scale.percent(index) + "%";
          return <line key={index} x1={x} x2={x} y1={12} y2={20} stroke="#a4c0c9" />;
        })}
        {inside && <line x1={scale.percent(zero) + "%"} x2={scale.percent(zero) + "%"}
          y1={0} y2={20} strokeWidth={4} stroke="#ffbc60" />}
        <circle cx={cursor} cy={9} r={5} fill="#5ee3d3" stroke="#102c3a" strokeWidth={2} />
      </svg>
      <div className="flex flex-wrap justify-between gap-x-2">
        <span>{offsetText(scale.ms(start))}</span>
        <strong>Now {offsetText(scale.ms(frame))}</strong>
        <span>{offsetText(scale.ms(end))}</span>
      </div>
    </div>
  );
}

function Jump({ scale, seek }: { scale: Scale; seek: (index: number) => void }) {
  const [value, fill] = useState("");
  const [error, explain] = useState("");
  function apply() {
    const frame = scale.frameAt(Number(value));
    if (!value) return explain("Enter an offset in milliseconds.");
    if (frame === null) return explain("Offset outside the selected range.");
    explain("");
    seek(frame);
  }
  return (
    <>
      <label className="flex flex-wrap items-center gap-2">
        Offset (ms)
        <input className="sidekick-focus-ring min-h-11 w-28 rounded border border-token-border px-2"
          type="number" step="any" value={value} onChange={(event) => {
            fill(event.target.value);
            explain("");
          }}
          onKeyDown={(event) => {
            if (event.key !== "Enter") return;
            event.preventDefault();
            apply();
          }} />
      </label>
      <Button variant="secondary" onClick={apply}>Go to Offset</Button>
      {error && <p role="alert">{error}</p>}
    </>
  );
}

export function TimeRuler({ data, start, end, frame, seek, children }: Props) {
  const [pin, set] = useState<{ data: KinematicsDocument; zero: number } | null>(null);
  if (pin && pin.data !== data) set(null);
  const zero = pin?.data === data ? pin.zero : null;
  const rate = data.frame_rate_hz;
  const supported = data.frames.length > 1 && Number.isFinite((data.frames.length - 1) * 1000 / rate);
  const scale = useMemo(() => zero !== null && supported
    ? clock(start, end, zero, rate) : null, [start, end, zero, rate, supported]);
  function mark() {
    seek(frame);
    set({ data, zero: frame });
  }
  return (
    <>
      <div className={scale ? "sticky top-0 z-10 rounded bg-(--sidekick-color-surface) pt-1 shadow-md" : ""}
        role={scale ? "region" : undefined} aria-label={scale ? "Pinned Playback" : undefined}>
        {children}
        {scale && zero !== null &&
          <Graduations scale={scale} start={start} end={end} frame={frame} zero={zero} />}
      </div>
      {supported && <div className="mt-2 flex flex-wrap items-center gap-2">
        <Button variant="secondary" aria-expanded={!!scale} onClick={scale ? () => set(null) : mark}>
          {scale ? "Unpin Time Ruler" : "Pin Time Ruler"}
        </Button>
        {scale && zero !== null && <>
          <span>Zero at Frame {zero + 1}</span>
          {(zero < start || zero > end) && <span>Zero outside range</span>}
          <Button variant="secondary" onClick={mark}>Set Zero Here</Button>
          <Jump key={[start, end, zero].join("-")} scale={scale} seek={seek} />
          <p className="text-xs">Signed capture time from zero. Jumps use the nearest sample and
            choose the earlier one on ties. The ruler shows the actual time, rounded to 0.01 ms.</p>
        </>}
      </div>}
    </>
  );
}
