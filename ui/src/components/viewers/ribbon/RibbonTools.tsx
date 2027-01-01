import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import { COLORS, MAX_STEPS } from "./range";
import type { useRibbon } from "./useRibbon";

interface Props extends ReturnType<typeof useRibbon> {
  grid: boolean;
  focus: (name: string) => void;
  toggleGrid: () => void;
}

export function RibbonTools({ data, ribbon, options, update, grid, toggleGrid, focus }: Props) {
  if (data.joints.length < 2 || data.frames.length < 2) return null;
  const { a, b, history, open, every, fill } = options;
  function elapsed(steps: number) {
    return Number(((steps * 1000) / data.frame_rate_hz).toFixed(2));
  }
  function marker(first: boolean) {
    const label = first ? "First Marker" : "Second Marker";
    function choose(index: number) {
      if (index === (first ? b : a)) update({ a: b, b: a });
      else update(first ? { a: index } : { b: index });
    }
    return (
      <label className="flex min-w-0 flex-auto flex-col gap-1">
        <span>
          <span aria-hidden="true" style={{ color: COLORS[first ? 0 : 1] }}>
            ●{" "}
          </span>
          {label}
        </span>
        <Select aria-label={label} value={first ? a : b} onChange={(e) => choose(+e.target.value)}>
          {data.joints.map(({ name }, i) => (
            <option key={name} value={i}>
              {name}
            </option>
          ))}
        </Select>
      </label>
    );
  }
  const range = ribbon?.range;
  return (
    <div className="mt-3 space-y-2">
      <Button variant="secondary" aria-expanded={open} onClick={() => update({ open: !open })}>
        Swing Ribbon
      </Button>
      {range && (
        <>
          <div className="flex flex-wrap items-end gap-3">
            {marker(true)}
            {marker(false)}
            <label className="flex flex-col gap-1">
              Ribbon History
              <Select
                aria-label="Ribbon History"
                value={history}
                onChange={(e) => update({ history: +e.target.value })}
              >
                {[25, 50, 100, 250, 500, 1000].map((ms) => (
                  <option key={ms} value={ms}>
                    {ms} ms
                  </option>
                ))}
              </Select>
            </label>
            <label className="flex flex-col gap-1">
              Crossbars
              <Select
                aria-label="Crossbars"
                value={every}
                onChange={(e) => update({ every: +e.target.value })}
              >
                <option value={0}>Off</option>
                {[1, 2, 5, 10, 20, 30, 60].map((step) => (
                  <option key={step} value={step}>
                    {step === 1 ? "Each frame" : step + " frames"}
                  </option>
                ))}
              </Select>
            </label>
            <label className="flex min-h-11 items-center gap-2">
              <input type="checkbox" checked={grid} onChange={toggleGrid} />
              Show Floor Grid
            </label>
            <label className="flex min-h-11 items-center gap-2">
              <input type="checkbox" checked={fill} onChange={() => update({ fill: !fill })} />
              Fill Ribbon
            </label>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={() => focus(data.joints[a].name)}>
              Focus First Marker
            </Button>
            <Button variant="secondary" onClick={() => focus(data.joints[b].name)}>
              Focus Second Marker
            </Button>
          </div>
          <p className="tabular-nums">
            {range.first === range.last
              ? "One sample · no trail yet"
              : `Recorded span · ${range.first + 1}–${range.last + 1} · ${elapsed(range.last - range.first)} ms`}
            {range.limited && ` · Limited to ${MAX_STEPS} intervals`}
          </p>
          {every > 0 && (
            <p>
              {every === 1 ? "Every frame" : "Every " + every + " frames"} · {elapsed(every)} ms
            </p>
          )}
          <p className="text-xs">
            In the 3D scene, older samples fade. The edges follow recorded markers, even in Smooth
            Motion. The fill illustrates the space between paths. It does not measure a swing plane.
          </p>
        </>
      )}
    </div>
  );
}
