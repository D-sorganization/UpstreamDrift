import { useMemo, useRef, useState } from "react";
import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import { saveBlob } from "@/utils/saveBlob";
import { fitToScene, type KinematicsDocument } from "../kinematicsDocument";
import { CardArt } from "./CardArt";
import { assign, buildSheet, PHASES, type Marks } from "./positions";

type Props = { data: KinematicsDocument; frame: number; seek: (frame: number) => void };

function Sheet({ data, frame, seek, marks, change }: Props & {
  marks: Marks;
  change: (marks: Marks) => void;
}) {
  const [phase, select] = useState(1);
  const [axis, setAxis] = useState<0 | 2>(0);
  const [error, explain] = useState("");
  const drawing = useRef<SVGSVGElement>(null);
  const place = useMemo(() => fitToScene(data), [data]);
  const { cards, links } = useMemo(() => buildSheet(data, marks, place), [data, marks, place]);
  const side = data.up_axis === "z" ? "−Y" : "+Z";
  const active = marks.get(phase);

  function mark(next: number | null) {
    try {
      change(assign(marks, phase, next, data.frames.length));
      explain("");
    } catch (cause) {
      explain((cause as Error).message);
    }
  }

  function download() {
    if (!drawing.current || !marks.size) return;
    const xml = new XMLSerializer().serializeToString(drawing.current);
    saveBlob(new Blob([xml], { type: "image/svg+xml" }), "swing-positions.svg");
  }

  return (
    <div className="mt-2 min-w-0 space-y-3">
      <p>Select a position and mark the current recorded frame. Skip any uncertain positions.
        Each mark needs a later frame than the previous position.</p>
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex items-center gap-2">
          Horizontal Axis
          <Select value={axis} onChange={(event) => setAxis(event.target.value === "2" ? 2 : 0)}>
            <option value={0}>+X</option><option value={2}>{side}</option>
          </Select>
        </label>
        <Button variant="secondary" disabled={!marks.size} onClick={download}>Save Sequence SVG</Button>
      </div>
      <div className="flex snap-x gap-2 overflow-x-auto p-1" role="group" aria-label="Swing Positions">
        {cards.map((card, i) => (
          <button type="button" key={i} aria-pressed={phase === i + 1}
            aria-label={`P${i + 1} ${PHASES[i]} · ${card ? "Frame " + (card.frame + 1) : "Unmarked"}`}
            className="sidekick-focus-ring w-52 shrink-0 snap-start rounded-xl border-2 border-transparent aria-pressed:border-current"
            onClick={() => { select(i + 1); explain(""); }}>
            <svg viewBox="0 0 228 256" className="block w-full" aria-hidden="true">
              <CardArt phase={i + 1} card={card} axis={axis} links={links} />
            </svg>
          </button>
        ))}
      </div>
      <p className="font-semibold">P{phase} · {PHASES[phase - 1]} · Current Frame {frame + 1}</p>
      <div className="flex flex-wrap gap-2">
        <Button variant="secondary" onClick={() => mark(frame)}>Mark Position</Button>
        <Button variant="secondary" disabled={active === undefined}
          onClick={() => active !== undefined && seek(active)}>Go to Pose</Button>
        <Button variant="secondary" disabled={active === undefined}
          onClick={() => mark(null)}>Remove Mark</Button>
      </div>
      {error && <p role="alert">{error}</p>}
      <p className="text-xs">Marks stay with this clip until replacement. Check the sequence before sharing.</p>
      <div hidden>
        <svg ref={drawing} viewBox="0 0 1220 640" width={1220} height={640}>
          <rect width={1220} height={640} fill="white" />
          <text x={20} y={34} fontFamily="system-ui, sans-serif" fontSize={24} fontWeight="700" fill="#123146">
            Swing Positions · {marks.size} of 10 marked
          </text>
          <text x={20} y={61} fontFamily="system-ui, sans-serif" fontSize={16} fill="#325462">
            Recorded at {data.frame_rate_hz} Hz · Right {axis === 0 ? "+X" : side} · Up +{data.up_axis.toUpperCase()}
            {" · Coach marks · Frames start at 1 · Time starts at 0 ms"}
          </text>
          {cards.map((card, i) => (
            <g key={i} transform={`translate(${20 + 238 * (i % 5)} ${84 + 270 * Math.floor(i / 5)})`}>
              <CardArt phase={i + 1} card={card} axis={axis} links={links} />
            </g>
          ))}
        </svg>
      </div>
    </div>
  );
}

export function PositionSheet({ data, frame, seek, drawing = data }: Props & { drawing?: KinematicsDocument }) {
  const [open, toggle] = useState(false);
  const [record, update] = useState({ data, marks: new Map() as Marks });
  if (record.data !== data) update({ data, marks: new Map() });
  return (
    <div className="mt-2 min-w-0">
      <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>
        Position Sheet
      </Button>
      {open && record.data === data &&
        <Sheet data={drawing} frame={frame} seek={seek} marks={record.marks}
          change={(marks) => update({ data, marks })} />}
    </div>
  );
}
