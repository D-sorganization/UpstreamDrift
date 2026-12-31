/**
 * Shared viewer for any tool result whose contract names `report_preview`
 * (#17289): a split pane on wide screens, Report and Artifacts tabs on phones.
 */

import { useId, useMemo, useState, useSyncExternalStore } from "react";
import {
  parseReportDocument,
  type ReportDocument,
  type ReportSection,
} from "./reportDocument";

const PHONE_QUERY = "(max-width: 767px)";
const TABS = ["Report", "Artifacts"] as const;

const TEXT = "var(--sidekick-color-text)";
const SURFACE = "var(--sidekick-color-surface)";
const MUTED = { color: "var(--sidekick-color-text-muted)" };
const LINK = { color: "var(--sidekick-color-link)" };
const BORDER = { borderColor: "var(--sidekick-color-border)" };
const BOX = {
  className: "rounded border p-3 text-sm wrap-anywhere",
  style: { ...BORDER, backgroundColor: SURFACE, color: TEXT },
};

function subscribePhone(onChange: () => void) {
  const media = window.matchMedia(PHONE_QUERY);
  media.addEventListener("change", onChange);
  return () => media.removeEventListener("change", onChange);
}
const isPhone = () => window.matchMedia(PHONE_QUERY).matches;

/** The ", 1.2 MB" suffix of an artifact, in decimal units. */
function formatSize(size?: number): string {
  if (size === undefined) return "";
  const units = ["B", "KB", "MB", "GB"];
  let unit = 0;
  // 999.95 and above would round to "1000.0" of the smaller unit.
  for (; size >= 999.95 && unit < 3; unit += 1) size /= 1000;
  return `, ${unit === 0 ? size : size.toFixed(1)} ${units[unit]}`;
}

function Section({ heading, paragraphs = [], rows = [] }: ReportSection) {
  return (
    <section className="mt-4">
      <h3 className="text-base font-semibold">{heading}</h3>
      {paragraphs.map((paragraph, index) => (
        <p key={index} className="mt-2 max-w-prose whitespace-pre-line">
          {paragraph}
        </p>
      ))}
      {rows.length > 0 && (
        <table aria-label={heading} className="mt-2 w-full table-fixed">
          <tbody>
            {rows.map(({ label, value, unit }, index) => (
              <tr key={index} className="border-t align-top" style={BORDER}>
                <th scope="row" className="py-1.5 pr-3 text-left font-normal">
                  {label}
                </th>
                <td className="py-1.5 font-semibold">
                  {unit === undefined ? value : `${value} ${unit}`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

function Report({ title, sections }: ReportDocument) {
  return (
    <article>
      <h2 className="text-xl font-bold">{title}</h2>
      {sections.length === 0 && <p style={MUTED}>No Report Sections</p>}
      {sections.map((section, index) => (
        <Section key={index} {...section} />
      ))}
    </article>
  );
}

function Artifacts({ artifacts }: ReportDocument) {
  return (
    <div>
      <h2 className="text-base font-semibold">Artifacts</h2>
      {artifacts.length === 0 && <p style={MUTED}>No Artifacts</p>}
      <ul>
        {artifacts.map(({ name, media_type, href, size_bytes }, index) => (
          <li key={index} className="border-b" style={BORDER}>
            <a
              href={href}
              download
              target="_blank"
              rel="noopener noreferrer"
              className="sidekick-focus-ring flex min-h-11 flex-col justify-center py-2"
            >
              <span className="font-semibold underline" style={LINK}>
                {name}
              </span>{" "}
              <span style={MUTED}>{media_type + formatSize(size_bytes)}</span>
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}

function PhoneTabs({ data }: { data: ReportDocument }) {
  const [active, setActive] = useState(0);
  const id = useId();
  return (
    <>
      <div
        role="tablist"
        aria-label="Report Views"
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
            className="sidekick-focus-ring min-h-11 flex-1 justify-center border-b-2 font-semibold"
            style={index === active ? { borderColor: TEXT } : BORDER}
          >
            {tab}
          </button>
        ))}
      </div>
      <div
        role="tabpanel"
        id={id}
        aria-labelledby={id + TABS[active]}
        tabIndex={0}
        className="sidekick-focus-ring"
      >
        {active === 0 ? <Report {...data} /> : <Artifacts {...data} />}
      </div>
    </>
  );
}

function parse(input: unknown): ReportDocument | string {
  try {
    return parseReportDocument(input);
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

/** `document` is the untrusted result body; it is validated before display. */
export function ReportPreviewViewer({ document }: { document: unknown }) {
  const data = useMemo(() => parse(document), [document]);
  const phone = useSyncExternalStore(subscribePhone, isPhone);
  if (typeof data === "string") {
    return <p role="alert" {...BOX}>{`Invalid Report: ${data}`}</p>;
  }
  if (data.sections.length === 0 && data.artifacts.length === 0) {
    return <p children="No Report to Display" role="status" {...BOX} />;
  }
  return (
    <section aria-label="Report Preview" {...BOX}>
      {phone ? (
        <PhoneTabs data={data} />
      ) : (
        <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,1fr)] gap-6">
          <Report {...data} />
          <Artifacts {...data} />
        </div>
      )}
    </section>
  );
}
