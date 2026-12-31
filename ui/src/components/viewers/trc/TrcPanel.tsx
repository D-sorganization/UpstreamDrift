import { useMemo, useRef, useState } from "react";
import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import { saveBlob } from "@/utils/saveBlob";
import type { KinematicsDocument } from "../kinematicsDocument";
import { inspectTrc, reviewClip, type TrcReview } from "./review";

type Props = { disabled: boolean; open: (clip: KinematicsDocument) => void };

function Selection({ source, open, disabled }: Props & { source: TrcReview }) {
  const [up, setUp] = useState("");
  const [choice, choose] = useState("");
  const { firstFrame, times, count, spans, rate, unit, missing, width } = source;
  const index = choice === "" ? -1 : Number(choice);
  const span = spans[index];
  const selected = useMemo(() =>
    span && (up === "y" || up === "z") ? reviewClip(source, index, up) : null,
  [span, source, index, up]);
  const bounds = (start: number, end: number) =>
    `Frames ${firstFrame + start}–${firstFrame + end} · ${times[start]}–${times[end]} s`;

  function save() {
    if (!selected) return;
    const json = new Blob([JSON.stringify(selected)], { type: "application/json" });
    saveBlob(json, "marker-review.json");
  }

  return (
    <div className="space-y-2 text-xs tabular-nums">
      <p>{count} frames · {rate} Hz · {width} markers · {unit}</p>
      <p>{bounds(0, count - 1)}</p>
      <p>{missing} missing marker samples of {count * width} · {spans.length} complete spans</p>
      {spans.length === 0 ? <p role="alert">No complete span. Check marker gaps in the source.</p> : <>
        <label className="block">
          Up Axis
          <Select value={up} className="block w-full" onChange={(e) => setUp(e.target.value)}>
            <option value="">Verify the vertical axis</option>
            <option value="y">+Y</option>
            <option value="z">+Z</option>
          </Select>
        </label>
        <label className="block">
          Complete Span
          {spans.length > 250 ? (
            <input type="number" min={1} max={spans.length} step={1}
              className="sidekick-focus-ring block min-h-11 w-full"
              placeholder={`Enter 1 to ${spans.length}`}
              value={choice === "" ? "" : index + 1}
              onChange={(e) => choose(e.target.value ? String(Number(e.target.value) - 1) : "")} />
          ) : <Select value={choice} className="block w-full" onChange={(e) => choose(e.target.value)}>
            <option value="">Choose recorded frames</option>
            {spans.map(({ start, end }, i) => (
              <option key={start} value={i}>{bounds(start, end)}</option>
            ))}
          </Select>}
        </label>
        {span && <p>{bounds(span.start, span.end)} · {span.end - span.start + 1} frames</p>}
        <p>Review starts at frame 1 and zero seconds. Markers stay unlinked.
          Saved JSON contains marker names and positions in metres.</p>
        <div className="flex flex-wrap gap-2">
          <Button variant="secondary" disabled={disabled || !selected}
            onClick={() => selected && open(selected)}>Open 3D Review</Button>
          <Button variant="secondary" disabled={!selected} onClick={save}>Save Review JSON</Button>
        </div>
      </>}
    </div>
  );
}

function Reader(props: Props) {
  const [source, show] = useState<{ id: number; data: TrcReview }>();
  const [error, explain] = useState("");
  const [busy, reading] = useState(false);
  const ticket = useRef(0);

  async function load(file: File) {
    const id = ++ticket.current;
    show(undefined);
    explain("");
    reading(true);
    try {
      if (file.size > 16 * 1024 * 1024) throw new RangeError("Choose a TRC file of 16 MiB or less");
      const text = await file.text();
      if (id === ticket.current) show({ id, data: inspectTrc(text) });
    } catch (cause) {
      if (id === ticket.current) explain((cause as Error).message);
    } finally {
      if (id === ticket.current) reading(false);
    }
  }

  return (
    <div className="mt-2 space-y-2">
      <label className="block">
        Local TRC File
        <input className="block min-h-11 w-full min-w-0 text-xs file:min-h-11"
          type="file" accept=".trc" disabled={props.disabled}
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) void load(file);
          }} />
      </label>
      <p className="text-xs">TRC v4 · Local review only · No upload</p>
      {busy && <p role="status">Reading Markers…</p>}
      {error && <p role="alert">{error}</p>}
      {source && <Selection key={source.id} {...props} source={source.data} />}
    </div>
  );
}

export function TrcPanel(props: Props) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="min-w-0 wrap-anywhere">
      <Button variant="secondary" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
        Review TRC Markers
      </Button>
      {expanded && <Reader {...props} />}
    </div>
  );
}
