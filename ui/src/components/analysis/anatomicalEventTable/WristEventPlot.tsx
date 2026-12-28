import { useMemo, useState } from "react";
import { Select } from "@/components/ui/Select";
import {
  formatFixed,
  type AnatomicalEventRow as Row,
  type AnatomicalEventTableDocument as Document,
} from "./eventTableView";
import { roles, wristEvents, type Role, type WristSeries } from "./wristEvents";

function title(id: string) {
  return id.replace(/_/g, " ").replace(/\b[a-z]/g, (ch) => ch.toUpperCase());
}

function offset(ms: number) {
  const amount = Number(formatFixed(ms, 1));
  return (amount < 0 ? "−" : amount > 0 ? "+" : "") + Math.abs(amount) + " ms";
}

function Reading({ row, pin, limit, role }: { row?: Row; pin?: Row; limit: number; role: Role }) {
  const value = row?.value_deg;
  const pinned = pin?.value_deg;
  const position = (n: number) => 50 + (n / limit) * 50 + "%";
  const label = title(role) + (row ? " · " + row.side : "");
  const shape =
    "absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 " +
    (role === "lead" ? "rounded-full" : "rounded-sm");
  const number = value == null ? "" : formatFixed(value, 2).replace("-", "−") + "°";
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap justify-between gap-x-2">
        <span>{label}</span>
        {value == null ? (
          <span className="text-amber-200">{row?.invalid_reason || "Unavailable"}</span>
        ) : (
          <strong>{number}</strong>
        )}
      </div>
      <div className="relative mx-2 h-5 rounded bg-white/5" aria-hidden="true">
        <span className="absolute inset-y-0 left-1/2 border-l border-white/40" />
        {pinned != null && (
          <span className={shape + " border-2 border-white"} style={{ left: position(pinned) }} />
        )}
        {value != null && (
          <span
            className={shape + (role === "lead" ? " bg-cyan-300" : " bg-orange-300")}
            style={{ left: position(value) }}
          />
        )}
      </div>
    </div>
  );
}

function Definition({ series, hands }: { series: WristSeries; hands: Role[] }) {
  const rows = series.events
    .flatMap((event) => hands.map((role) => event[role]))
    .filter((r): r is Row => !!r);
  const sources = new Set(rows.map((r) => r.observability));
  const calibration = new Set(rows.flatMap((r) => r.calibration));
  return (
    <div className="space-y-1">
      <p>{series.sign}</p>
      {sources.has("fitted_grip_rotation") && (
        <p className="text-amber-200">Fitted grip rotation · model estimate of hand motion.</p>
      )}
      <details>
        <summary className="cursor-pointer py-2">Definition and Calibration</summary>
        {hands.map((role) => (
          <p className="mb-2" key={role}>
            {series.definitions[role]?.description}
          </p>
        ))}
        <p>{series.definitions[hands[0]]?.frame}</p>
        <p>Observability · {Array.from(sources).join(", ")}</p>
        <p>Calibration · {Array.from(calibration).join(", ") || "Unreported"}</p>
      </details>
    </div>
  );
}

function Snapshots({ groups }: { groups: WristSeries[] }) {
  const [term, select] = useState("");
  const [hand, show] = useState("both");
  const [anchor, pin] = useState("impact");
  const series = groups.find((group) => group.id === term) ?? groups[0];
  const { limit, events } = series;
  const pinned = events.find((event) => event.name === anchor) ?? events[0];
  const available = roles.filter((role) => series.definitions[role]);
  const selection = available.some((role) => role === hand) ? hand : "both";
  const hands = available.filter((role) => selection === "both" || role === selection);
  return (
    <section
      aria-label="Angle Snapshots"
      className="space-y-3 rounded-xl bg-black/25 p-3 text-xs text-white tabular-nums [overflow-wrap:anywhere]"
    >
      <label className="flex min-w-0 flex-col gap-1">
        Anatomical Term
        <Select
          inputSize="sm"
          value={series.id}
          onChange={(e) => select(e.target.value)}
          className="w-full"
        >
          {groups.map(({ id }) => (
            <option value={id} key={id}>
              {title(id)}
            </option>
          ))}
        </Select>
      </label>
      <div className="flex flex-wrap gap-2">
        <label className="flex min-w-0 flex-auto flex-col gap-1">
          Hands
          <Select inputSize="sm" value={selection} onChange={(e) => show(e.target.value)}>
            <option value="both">All Available</option>
            {available.map((role) => (
              <option value={role} key={role}>
                {title(role)}
              </option>
            ))}
          </Select>
        </label>
        <label className="flex min-w-0 flex-auto flex-col gap-1">
          Pinned Event
          <Select inputSize="sm" value={pinned.name} onChange={(e) => pin(e.target.value)}>
            {events.map(({ name }) => (
              <option key={name} value={name}>
                {title(name)}
              </option>
            ))}
          </Select>
        </label>
      </div>
      <Definition series={series} hands={hands} />
      <p>
        Solid marks show event readings. White outlines repeat the pin where available. Time is
        relative to the pin.
      </p>
      <div className="flex justify-between">
        <span>−{limit}°</span>
        <span>0°</span>
        <span>+{limit}°</span>
      </div>
      {events.map((event) => (
        <div key={event.name} className="space-y-2 border-t border-white/20 pt-3">
          <div className="flex flex-wrap justify-between gap-1">
            <strong>
              {title(event.name)}
              {event === pinned ? " · Pin" : ""}
            </strong>
            <span>{offset((event.time_s - pinned.time_s) * 1000)}</span>
          </div>
          <p className="text-white/75">
            Frame {event.frame} · {formatFixed(event.time_s, 3)} s
          </p>
          {hands.map((role) => (
            <Reading key={role} role={role} row={event[role]} pin={pinned[role]} limit={limit} />
          ))}
        </div>
      ))}
    </section>
  );
}

export function WristEventPlot({ document }: { document: Document }) {
  const groups = useMemo(() => wristEvents(document), [document]);
  if (!groups.length) return null;
  return (
    <details>
      <summary className="cursor-pointer py-3 text-sm font-semibold text-white">
        Wrist and Forearm Snapshots
      </summary>
      <Snapshots groups={groups} />
    </details>
  );
}
