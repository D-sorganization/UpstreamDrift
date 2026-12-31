/**
 * Shared viewer for any tool result whose contract names `dispersion_chart`
 * (#17286): a split pane on wide screens, Chart and Data tabs on phones.
 */

import { useId, useMemo, useState, useSyncExternalStore } from "react";
import * as Recharts from "recharts";
import {
  parseDispersionDocument,
  type DispersionDocument,
  type DispersionEllipse,
  type DispersionPoint,
} from "./dispersionDocument";

const PHONE_QUERY = "(max-width: 767px)";
const TABS = ["Chart", "Data"] as const;
// Hues stay apart for color-blind readers on both themes. The two cycles differ
// in length, so 12 series keep a unique pair of color and shape.
const COLORS = ["#3987e5", "#d95926", "#199e70"];
const SHAPES = ["circle", "triangle", "square", "diamond"] as const;

const TEXT = "var(--sidekick-color-text)";
const MUTED = "var(--sidekick-color-text-muted)";
const BORDER = "var(--sidekick-color-border)";
const SURFACE = "var(--sidekick-color-surface)";
const PANEL = { backgroundColor: SURFACE, borderColor: BORDER, color: TEXT };
const BOX = { className: "rounded border p-3 text-sm", style: PANEL };
const EMPTY = <p children="No Shots to Display" role="status" {...BOX} />;
const MARGIN = { top: 8, right: 16, bottom: 20, left: 8 };
const TICK = { fill: MUTED, fontSize: 12 };
const AXIS = { type: "number", unit: " m", stroke: MUTED, tick: TICK } as const;

function subscribePhone(onChange: () => void) {
  const media = window.matchMedia(PHONE_QUERY);
  media.addEventListener("change", onChange);
  return () => media.removeEventListener("change", onChange);
}
const isPhone = () => window.matchMedia(PHONE_QUERY).matches;

type Layer = Omit<Recharts.ScatterProps, "data" | "name" | "ref"> & {
  name: string;
  data: DispersionPoint[];
};
const symbol = (shape: Recharts.SymbolType) => ({ shape, legendType: shape });

function ellipseLayer(ellipse: DispersionEllipse): Layer {
  const cos = Math.cos(ellipse.angle_rad);
  const sin = Math.sin(ellipse.angle_rad);
  const data = Array.from({ length: 65 }, (_, step) => {
    const t = (Math.PI * step) / 32;
    const major = (ellipse.major_axis_m / 2) * Math.cos(t);
    const minor = (ellipse.minor_axis_m / 2) * Math.sin(t);
    return {
      carry_m: ellipse.center_carry_m + major * cos - minor * sin,
      offline_m: ellipse.center_offline_m + major * sin + minor * cos,
    };
  });
  return {
    name: "Dispersion Ellipse",
    data,
    fill: MUTED,
    line: { stroke: MUTED, strokeWidth: 2 },
    shape: () => <g />,
    legendType: "plainline",
    tooltipType: "none",
  };
}

type ViewProps = { data: DispersionDocument };

function ShotChart({ data: { shots, target, ellipse } }: ViewProps) {
  const names = [...new Set(shots.map((shot) => shot.series))];
  const layers: Layer[] = names.map((name, index) => ({
    name: name ?? "Shots",
    data: shots.filter((shot) => shot.series === name),
    fill: COLORS[index % COLORS.length],
    ...symbol(SHAPES[index % SHAPES.length]),
  }));
  const cross = { name: "Target", fill: TEXT, ...symbol("cross") };
  if (target) layers.push({ ...cross, data: [target] });
  if (ellipse) layers.unshift(ellipseLayer(ellipse));
  // Symmetric about the target line, so left and right misses compare by eye.
  const misses = layers.flatMap(({ data }) => data.map((p) => p.offline_m));
  const widest = misses.reduce((a, b) => Math.max(a, Math.abs(b)), 1);
  const reach = Math.ceil(widest / 10) * 10;
  const label = `Dispersion Chart: ${shots.length} Shots`;
  return (
    <div role="img" aria-label={label} className="h-96">
      <Recharts.ResponsiveContainer width="100%" height="100%">
        <Recharts.ScatterChart accessibilityLayer={false} margin={MARGIN}>
          <Recharts.CartesianGrid stroke={BORDER} />
          <Recharts.XAxis
            {...AXIS}
            dataKey="offline_m"
            name="Offline"
            domain={[-reach, reach]}
            label={{ ...TICK, value: "Offline (Right Positive)", dy: 20 }}
          />
          <Recharts.YAxis
            {...AXIS}
            dataKey="carry_m"
            name="Carry"
            domain={["auto", "auto"]}
            width={72}
            label={{ ...TICK, value: "Carry", angle: -90, dx: -28 }}
          />
          <Recharts.Tooltip
            formatter={(value) => Number(value).toFixed(1)}
            contentStyle={PANEL}
            itemStyle={{ color: TEXT }}
          />
          <Recharts.Legend
            verticalAlign="top"
            wrapperStyle={{ fontSize: 12, paddingBottom: 8 }}
            formatter={(name) => <span style={{ color: MUTED }}>{name}</span>}
          />
          {layers.map((layer, index) => (
            <Recharts.Scatter
              key={index}
              isAnimationActive={false}
              {...layer}
            />
          ))}
        </Recharts.ScatterChart>
      </Recharts.ResponsiveContainer>
    </div>
  );
}

function ShotData({ data: { shots } }: ViewProps) {
  const mean = (key: "carry_m" | "offline_m") =>
    shots.reduce((sum, shot) => sum + shot[key] / shots.length, 0).toFixed(1);
  return (
    <div>
      <dl className="mb-3 grid grid-flow-col grid-rows-2 [&>dd]:font-semibold">
        <dt>Shots</dt>
        <dd>{shots.length}</dd>
        <dt>Mean Carry</dt>
        <dd>{mean("carry_m")} m</dd>
        <dt>Mean Offline</dt>
        <dd>{mean("offline_m")} m</dd>
      </dl>
      <div
        role="region"
        aria-label="Shot Data Table"
        tabIndex={0}
        className="focus-ring max-h-76 overflow-auto [&_td]:p-1 [&_th]:p-1"
      >
        <table aria-label="Shot Data" className="w-full text-right">
          <thead className="sticky top-0" style={PANEL}>
            <tr>
              <th scope="col">Shot</th>
              <th scope="col">Series</th>
              <th scope="col">Carry (m)</th>
              <th scope="col">Offline (m)</th>
            </tr>
          </thead>
          <tbody>
            {shots.map((shot, index) => (
              <tr key={index} className="border-t" style={PANEL}>
                <td>{index + 1}</td>
                <td>{shot.series ?? "—"}</td>
                <td>{shot.carry_m.toFixed(1)}</td>
                <td>{shot.offline_m.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function PhoneTabs({ data }: ViewProps) {
  const [active, setActive] = useState(0);
  const id = useId();
  return (
    <>
      <div
        role="tablist"
        aria-label="Dispersion Views"
        className="mb-3 flex"
        onKeyDown={({ key, currentTarget }) => {
          if (key !== "ArrowLeft" && key !== "ArrowRight") return;
          const next = 1 - active; // Two tabs: either arrow reaches the other.
          setActive(next);
          currentTarget.querySelectorAll("button")[next].focus();
        }}
      >
        {TABS.map((tab, index) => (
          <button
            key={tab}
            type="button"
            role="tab"
            id={id + tab}
            aria-controls={id}
            aria-selected={index === active}
            tabIndex={index === active ? 0 : -1}
            onClick={() => setActive(index)}
            className="focus-ring min-h-11 flex-1 justify-center border-b-2 font-semibold"
            style={{ borderColor: index === active ? TEXT : BORDER }}
          >
            {tab}
          </button>
        ))}
      </div>
      <div role="tabpanel" id={id} aria-labelledby={id + TABS[active]}>
        {active === 0 ? <ShotChart data={data} /> : <ShotData data={data} />}
      </div>
    </>
  );
}

function parse(input: unknown): DispersionDocument | string {
  try {
    return parseDispersionDocument(input);
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

/** `document` is the untrusted result body; it is validated before drawing. */
export function DispersionChartViewer({ document }: { document: unknown }) {
  const data = useMemo(() => parse(document), [document]);
  const phone = useSyncExternalStore(subscribePhone, isPhone);
  if (typeof data === "string") {
    return <p role="alert" {...BOX}>{`Invalid Dispersion Data: ${data}`}</p>;
  }
  if (data.shots.length === 0) return EMPTY;
  return (
    <section aria-label="Shot Dispersion" {...BOX}>
      {phone ? (
        <PhoneTabs data={data} />
      ) : (
        <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,1fr)] gap-4">
          <ShotChart data={data} />
          <ShotData data={data} />
        </div>
      )}
    </section>
  );
}
