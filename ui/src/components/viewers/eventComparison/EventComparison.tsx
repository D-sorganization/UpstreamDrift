import { memo, useId, useRef, useState } from "react";
import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import { parseKinematicsDocument, type KinematicsDocument } from "../kinematicsDocument";
import { readLocalClip } from "../localClip";
import { ComparisonPlot, type Selection } from "./ComparisonPlot";
import type { Metric } from "./motion";

type Props = { data: KinematicsDocument; frame: number };

function Landmark({ title, selection, change }: {
  title: string;
  selection: Selection;
  change: (next: Selection) => void;
}) {
  return (
    <label className="min-w-0">
      {title}
      <Select className="block w-full" value={selection.joint}
        onChange={(event) => change({ ...selection, joint: Number(event.target.value) })}>
        {selection.data.joints.map(({ name }, index) =>
          <option key={name} value={index}>{name}</option>)}
      </Select>
    </label>
  );
}

function Compare({ data, frame, other }: Props & { other: KinematicsDocument }) {
  const [primary, setPrimary] = useState({ data, joint: 0, anchor: 0 });
  const [reference, setReference] = useState({ data: other, joint: 0, anchor: 0 });
  const [metric, setMetric] = useState<Metric>("height");
  const event = useId();

  return (
    <>
      <p>Choose equivalent landmarks. Set both events to the same known position in the swing.
        The first frame is the default for each clip.</p>
      <div className="grid gap-3 sm:grid-cols-2">
        <Landmark title="Primary Joint" selection={primary} change={setPrimary} />
        <Landmark title="Reference Joint" selection={reference} change={setReference} />
        <div className="space-y-1">
          <p>Primary Event · Frame {primary.anchor + 1}</p>
          <Button variant="secondary" onClick={() => setPrimary({ ...primary, anchor: frame })}>
            Mark Current Frame
          </Button>
        </div>
        <div className="min-w-0">
          <label htmlFor={event}>Reference Event Frame</label> · {reference.anchor + 1}
          <input id={event} className="sidekick-focus-ring block h-11 w-full" type="range"
            min={1} max={other.frames.length} value={reference.anchor + 1}
            onChange={(e) => setReference({ ...reference, anchor: Number(e.target.value) - 1 })} />
        </div>
      </div>
      <label className="block">
        Measure
        <Select className="block w-full" value={metric}
          onChange={(e) => setMetric(e.target.value === "height" ? "height" : "horizontal")}>
          <option value="height">Height Change</option>
          <option value="horizontal">Horizontal Displacement</option>
        </Select>
      </label>
      <ComparisonPlot primary={primary} reference={reference} frame={frame} metric={metric} />
      <p className="text-xs">
        Measurements use each clip’s own up axis and event origin. Horizontal displacement
        is straight-line distance in the horizontal plane. Body sizes and timing are unscaled.
      </p>
    </>
  );
}

function ReferenceFile({ data, frame }: Props) {
  const [reading, setReading] = useState(false);
  const [error, setError] = useState("");
  const [other, setOther] = useState<{ name: string; clip: KinematicsDocument; revision: number }>();
  const input = useRef<HTMLInputElement>(null);
  const latest = useRef(0);
  // The picker stays enabled so that it keeps keyboard focus. The last choice wins.
  async function read(file: File) {
    const revision = ++latest.current;
    setReading(true);
    setError("");
    setOther(undefined);
    try {
      const parsed = parseKinematicsDocument(await readLocalClip(file));
      if (!parsed.frames.length || !parsed.joints.length) throw new Error("Empty reference clip");
      if (revision === latest.current) setOther({ name: file.name, clip: parsed, revision });
    } catch (problem) {
      if (revision === latest.current) setError((problem as Error).message);
    } finally {
      if (revision === latest.current) setReading(false);
    }
  }

  return (
    <div className="mt-2 min-w-0 space-y-3 rounded border border-token-border p-3">
      <label className="block">
        Reference Clip
        <input ref={input} type="file" accept=".json,application/json"
          className="sidekick-focus-ring mt-1 block min-h-11 w-full min-w-0 text-xs file:min-h-11 file:rounded file:bg-(--sidekick-color-selection) file:px-3 file:text-(--sidekick-color-selection-text)"
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) void read(file);
          }} />
      </label>
      <p className="text-xs">Local kinematics JSON · Up to 32 MiB · Stays on this device</p>
      {error && <p role="alert">{error}</p>}
      {reading && <p role="status">Reading Reference…</p>}
      {other && <>
        <p>Loaded Reference · <strong>{other.name}</strong></p>
        <Compare key={other.revision} data={data} frame={frame} other={other.clip} />
        <Button variant="secondary" onClick={() => {
          setOther(undefined);
          input.current?.focus(); // This button is about to disappear.
        }}>Remove Reference</Button>
      </>}
    </div>
  );
}

/** Closing or replacing the primary unmounts the local file and selection. */
export const EventComparison = memo(function EventComparison({ data, frame }: Props) {
  const [openFor, show] = useState<KinematicsDocument | null>(null);
  if (openFor && openFor !== data) show(null);
  const open = openFor === data;
  return (
    <div className="mt-2">
      <Button variant="secondary" aria-expanded={open} onClick={() => show(open ? null : data)}>
        Compare Local Swing
      </Button>
      {open && <ReferenceFile data={data} frame={frame} />}
    </div>
  );
});
