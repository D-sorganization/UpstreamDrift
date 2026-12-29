/**
 * Anatomical event table (HRG-E4, issue #13175).
 *
 * Web parity with the canonical PyQt `AnatomicalEventTableWidget`: it renders
 * the event-table export document through `buildEventTableView`, the mirror of
 * the Python view, so both surfaces show the same text. A missing value shows
 * its reason as the cell title as well as in the Note column. The document is
 * fetched from `POST /api/biomechanics/anatomical-event-table` by
 * `AnatomicalEventTableFromApi`; this component stays presentational.
 */

import { useState } from "react";
import { Select } from "@/components/ui/Select";
import { displayWristEvents, presets, supportsPresets, type Convention } from "./wristEvents";
import {
  EVENT_TABLE_COLUMNS,
  MISSING_TEXT,
  buildEventTableView,
  type AnatomicalEventTableDocument,
  type EventTableView,
} from "./eventTableView";
import { WristEventPlot } from "./WristEventPlot";

const TERM_COLUMN = EVENT_TABLE_COLUMNS.indexOf("Term");
const VALUE_COLUMN = EVENT_TABLE_COLUMNS.indexOf("Value (deg)");
const NOTE_COLUMN = EVENT_TABLE_COLUMNS.indexOf("Note");

export interface AnatomicalEventTableProps {
  document: AnatomicalEventTableDocument;
}

function toView(document: AnatomicalEventTableDocument): EventTableView | Error {
  try {
    return buildEventTableView(document);
  } catch (error) {
    return error instanceof Error ? error : new Error(String(error));
  }
}

export function AnatomicalEventTable({ document }: AnatomicalEventTableProps) {
  const [choice, choose] = useState<Convention>("isb");
  const [relative, setRelative] = useState(false);
  const source = toView(document);
  const enabled = !(source instanceof Error) && supportsPresets(document);
  const convention = enabled ? choice : "isb";
  const hasAddress = enabled && !!document.events.address;
  const zeroed = hasAddress && relative && convention === "wrist_imu_sidecar";
  const display = displayWristEvents(document, convention, zeroed);
  const view = display === document ? source : toView(display);
  if (view instanceof Error) {
    return (
      <p role="alert" className="text-sm text-red-400">
        {view.message}
      </p>
    );
  }
  return (
    <div className="space-y-2">
      <p data-testid="anatomical-event-table-caption" className="text-xs text-gray-400">
        {view.caption}
      </p>
      {enabled && (
        <div className="flex flex-wrap items-end gap-3 rounded-lg border border-white/10 bg-slate-800/60 p-3 text-xs text-white">
          <label className="flex min-w-0 flex-col gap-1 font-medium">
            Wrist Convention
            <Select
              inputSize="sm"
              value={convention}
              onChange={(e) => choose(e.target.value as Convention)}
            >
              {Object.entries(presets).map(([key, name]) => (
                <option key={key} value={key}>
                  {name}
                </option>
              ))}
            </Select>
          </label>
          {convention === "wrist_imu_sidecar" && (
            <label className="flex flex-col gap-1 font-medium">
              Zero Reference
              <Select
                inputSize="sm"
                value={zeroed ? "address" : "neutral"}
                onChange={(e) => setRelative(e.target.value === "address")}
              >
                <option value="neutral">Neutral</option>
                <option disabled={!hasAddress} value="address">
                  {hasAddress ? "Address" : "Address unavailable"}
                </option>
              </Select>
            </label>
          )}
          <span className="pb-1 text-slate-300" aria-live="polite">
            {convention === "isb"
              ? "Flexion + · Ulnar +"
              : convention === "amm"
                ? "Extension + · Ulnar +"
                : "Extension + · Radial +"}
            {" · Pronation +"}
            {zeroed && " · Relative to Address"}
          </span>
        </div>
      )}
      <WristEventPlot document={display} sidecar={convention === "wrist_imu_sidecar"} />
      <div className="overflow-x-auto" role="region" aria-label="Event Readings" tabIndex={0}>
        <table data-testid="anatomical-event-table" className="w-full text-xs">
          <thead>
            <tr>
              {view.columns.map((column) => (
                <th key={column} scope="col" className="px-2 py-1 text-left">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {view.rows.map((row) => (
              <tr key={`${row[0]}-${row[3]}`}>
                {row.map((text, c) => (
                  <td
                    key={view.columns[c]}
                    className="px-2 py-1"
                    title={
                      c === VALUE_COLUMN && text === MISSING_TEXT ? row[NOTE_COLUMN] : undefined
                    }
                  >
                    {c === TERM_COLUMN &&
                    convention !== "isb" &&
                    display.terms[text] !== document.terms[text] ? (
                      <span className="block min-w-40" title={display.terms[text].sign_convention}>
                        {text.replace(/^(lead|trail)_/, "").replace(/_/g, " ")}
                        <span className="block text-slate-300">
                          {display.terms[text].sign_convention.split(" / ")[0]}
                        </span>
                      </span>
                    ) : (
                      text
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
