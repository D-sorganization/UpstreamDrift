import { useMemo } from "react";
import type { KinematicsDocument } from "../kinematicsDocument";
import { elapsed, nearest, series, traceIndices, type Metric } from "./motion";

export type Selection = { data: KinematicsDocument; joint: number; anchor: number };

function measure({ data, joint, anchor }: Selection, metric: Metric) {
  const values = series(data, joint, anchor, metric);
  const time = (i: number) => elapsed(i, anchor, data.frame_rate_hz);
  return { values, time, first: time(0), last: time(values.length - 1) };
}

function plot(primary: Selection, reference: Selection, metric: Metric) {
  const a = measure(primary, metric);
  const b = measure(reference, metric);
  const start = Math.min(a.first, b.first);
  const end = Math.max(a.last, b.last);
  let low = 0;
  let high = 0;
  for (const { values } of [a, b]) {
    for (const value of values) {
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  if (!Number.isFinite(end - start) || !Number.isFinite(high - low))
    throw new RangeError("Unsupported measurement range");
  const x = (ms: number) => start === end ? 240 : 16 + (ms - start) / (end - start) * 448;
  const y = (value: number) => high === low ? 90 : 162 - (value - low) / (high - low) * 144;
  function trace({ time, values }: typeof a, anchor: number) {
    const indices = new Set([...traceIndices(values), anchor]);
    return [...indices].sort((l, r) => l - r).map((i) =>
      x(time(i)).toFixed(2) + "," + y(values[i]).toFixed(2)).join(" ");
  }
  return { a, b, x, y, high, low, start, end, first: trace(a, primary.anchor), second: trace(b, reference.anchor) };
}

function metres(value: number) {
  const text = value.toFixed(3);
  return (text === "-0.000" ? "0.000" : text.replace("-", "−")) + " m";
}

function ms(value: number) {
  const rounded = Number(value.toFixed(3));
  return String(rounded).replace("-", "−") + " ms";
}

type Props = { primary: Selection; reference: Selection; frame: number; metric: Metric };

export function ComparisonPlot({ primary, reference, frame, metric }: Props) {
  const chart = useMemo(() => {
    try {
      return plot(primary, reference, metric);
    } catch (error) {
      return (error as Error).message;
    }
  }, [primary, reference, metric]);
  if (typeof chart === "string") return <p role="alert">{chart}</p>;
  const { a, b, x, y, high, low, start, end } = chart;
  const title = metric === "height" ? "Height Change" : "Horizontal Displacement";
  const time = a.time(frame);
  const match = nearest(reference.data, reference.anchor, time);

  return (
    <div className="min-w-0 space-y-2 tabular-nums">
      <figure className="mx-auto max-w-3xl rounded-lg bg-[#102335] p-3 text-white">
        <figcaption className="flex flex-wrap justify-between gap-1 text-xs">
          <strong>{title} (m)</strong>
          <span>{metres(low)} to {metres(high)}</span>
        </figcaption>
        <svg role="img" aria-label={title + " against time from event"}
          viewBox="0 0 480 180" className="mx-auto block w-full max-w-3xl">
          <path d={`M16 ${y(0)}H464 M${x(0)} 6V174`} stroke="#7396ac" strokeDasharray="2 4" />
          <line x1={x(time)} y1="6" x2={x(time)} y2="174" stroke="white" opacity=".65" />
          <circle cx={x(0)} cy={y(0)} r="3" fill="white" />
          <polyline points={chart.first} fill="none" stroke="#58e6d9" strokeWidth="3" />
          <polyline points={chart.second} fill="none" stroke="#ffc475" strokeWidth="3" strokeDasharray="7 5" />
          <circle cx={x(time)} cy={y(a.values[frame])} r="5" fill="#58e6d9" />
          {match && <circle cx={x(b.time(match.index))} cy={y(b.values[match.index])}
            r="8" fill="none" stroke="#ffc475" strokeWidth="2.5" />}
        </svg>
        <div className="flex flex-wrap justify-between gap-2 text-xs">
          <span>{ms(start)}</span><strong>Cursor {ms(time)}</strong><span>{ms(end)}</span>
        </div>
      </figure>
      <dl className="grid gap-3 sm:grid-cols-2">
        <div>
          <dt>Primary · Solid</dt>
          <dd className="text-lg font-semibold">{metres(a.values[frame])}</dd>
          <dd>Frame {frame + 1} · {primary.data.frame_rate_hz} Hz</dd>
        </div>
        <div>
          <dt>Reference · Dashed · {reference.data.frame_rate_hz} Hz</dt>
          {match ? <>
            <dd className="text-lg font-semibold">{metres(b.values[match.index])}</dd>
            <dd>Frame {match.index + 1} · Offset {ms(match.offset)}</dd>
          </> : <dd>Outside Reference Clip</dd>}
        </div>
      </dl>
      <p className="text-xs">
        Dotted axes mark zero. Offset is reference time minus primary time.
        The closest recorded sample wins, with ties going to the earlier one.
      </p>
    </div>
  );
}
