import { useEffect, useRef, useState } from "react";
import { ChartScatter, Download, Spline } from "lucide-react";
import { apiFetch, apiFetchBlob, describeApiError } from "@/api/fetch";
import type { LabControls, LabPreview, LabRequest } from "@/api/generated/types";
import { saveBlob } from "@/utils/saveBlob";
import { ScenarioForm, type PreviewRequest } from "./ScenarioForm";

const endpoint = "/api/v1/tools/shot-lab";
const headerNotes = [
  "Simulated",
  "Assumed variability",
  "Golfer does not adapt",
  "distance unvalidated (#15443)",
];

export function ShotViewSwitch({
  showLab,
  onChange,
}: {
  showLab: boolean;
  onChange: (lab: boolean) => void;
}) {
  const views = [
    { label: "Shot Tracer", icon: Spline, lab: false },
    { label: "Shot Lab", icon: ChartScatter, lab: true },
  ];
  return (
    <div role="group" aria-label="Shot view" className="flex border-b border-gray-700 bg-gray-900 px-3">
      {views.map(({ label, icon: Icon, lab }) => (
        <button
          key={label}
          type="button"
          aria-pressed={showLab === lab}
          onClick={() => onChange(lab)}
          className="focus-ring flex min-h-12 items-center gap-2 border-b-2 border-transparent px-4 text-sm font-semibold text-gray-300 hover:text-white aria-pressed:border-emerald-400 aria-pressed:text-emerald-300"
        >
          <Icon size={18} aria-hidden="true" />
          {label}
        </button>
      ))}
    </div>
  );
}

function QuickStart() {
  return (
    <div className="mx-auto max-w-xl py-6 sm:py-12">
      <h2 className="heading-section">Quick Start</h2>
      <ol className="mt-4 list-decimal space-y-3 pl-5 text-sm leading-relaxed text-gray-300 marker:text-emerald-300">
        <li>Choose <strong>Fade (illustrative)</strong> and run a preview to compare it with neutral.</li>
        <li>Change aim or ball position, then run again with the same seed.</li>
        <li>Turn off setup or residual variability to see how the pattern changes.</li>
      </ol>
      <p className="mt-6 border-t border-gray-700 pt-4 text-sm text-gray-400">
        Positive aim points right for either hand. Positive ball position moves the ball toward the target.
        Open alignment and strong grip are relative to the golfer.
      </p>
    </div>
  );
}

/** This component unmounts when the preview is cleared, including on any edit. */
function VideoExport({ request }: { request: LabRequest }) {
  const active = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [downloaded, setDownloaded] = useState(false);

  useEffect(() => () => active.current?.abort(), []);

  async function exportVideo() {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setError("");
    setDownloaded(false);
    try {
      const blob = await apiFetchBlob(endpoint + "/video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
        signal: controller.signal,
        timeoutMs: 180_000,
      });
      if (controller.signal.aborted) return;
      if (!blob.size || blob.type.split(";")[0] !== "video/mp4") {
        throw new TypeError("Shot Lab did not return an MP4 video.");
      }
      saveBlob(blob, "shot-lab-" + request.preset + ".mp4");
      setDownloaded(true);
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(describeApiError(err, "Shot Lab", "Video export failed."));
      }
    } finally {
      active.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <button
        type="button"
        onClick={exportVideo}
        disabled={busy}
        className="focus-ring flex min-h-11 items-center gap-2 rounded-md border border-emerald-400 px-4 font-semibold text-emerald-300 hover:bg-emerald-950 disabled:opacity-60"
      >
        <Download size={16} aria-hidden="true" />
        {busy ? "Exporting…" : "Export Video"}
      </button>
      {error && <p role="alert" className="text-red-300">{error}</p>}
      {downloaded && <p role="status">Video download started.</p>}
    </div>
  );
}

function Results({ preview }: { preview: LabPreview }) {
  // A neutral comparison can have valid flights even when the selection missed.
  const selected = preview.groups[preview.groups.length - 1];
  const canExport = preview.plots.length > 0 && selected?.flights.some(Boolean);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="heading-section">Preview Results</h2>
        {canExport && <VideoExport request={preview.request} />}
      </div>
      {preview.notes.map((note, index) => {
        // On phones the header scrolls away, so retain its warning with the plots.
        const inHeader = index === 0 && note === headerNotes.join(" · ");
        return (
          <p key={note} className={inHeader ? "text-sm lg:hidden" : "text-sm text-gray-200"}>
            {note}
          </p>
        );
      })}
      <div className="grid gap-4 xl:grid-cols-2">
        {preview.groups.map(({ label, readout, summary }) => (
          <section key={label} className="border-l-2 border-emerald-400 pl-3 text-sm">
            <h3 className="heading-section">{label}</h3>
            <p className="my-1 font-medium text-gray-100">{summary}</p>
            <p className="leading-relaxed text-gray-300">{readout}</p>
          </section>
        ))}
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
        {preview.plots.map(({ title, png }) => (
          <img
            key={title}
            alt={title}
            src={"data:image/png;base64," + png}
            width={600}
            height={405}
            className="mx-auto h-auto w-full max-w-[600px] rounded-md bg-white"
          />
        ))}
      </div>
    </div>
  );
}

export function ShotLab() {
  const [controls, setControls] = useState<LabControls>();
  const [preview, setPreview] = useState<LabPreview>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const active = useRef<AbortController | null>(null);
  const output = useRef<HTMLElement>(null);

  useEffect(() => {
    const load = new AbortController();
    apiFetch<LabControls>(endpoint + "/controls", { signal: load.signal })
      .then((data) => {
        if (!load.signal.aborted) setControls(data);
      })
      .catch((err) => {
        if (!load.signal.aborted) {
          setError(describeApiError(err, "Shot Lab", "Could not load controls."));
        }
      });
    return () => {
      load.abort();
      active.current?.abort();
    };
  }, []);

  function clearPreview() {
    active.current?.abort();
    setBusy(false);
    setError("");
    setPreview(undefined);
  }

  useEffect(() => {
    // On small screens the results follow the form, so reveal them after layout.
    if (preview || error || busy) output.current?.scrollIntoView?.({ block: "start" });
  }, [preview, error, busy]);

  async function run(request: PreviewRequest) {
    clearPreview();
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    try {
      const data = await apiFetch<LabPreview>(endpoint + "/preview", {
        method: "POST",
        body: JSON.stringify(request),
        signal: controller.signal,
        timeoutMs: 120_000,
      });
      if (!controller.signal.aborted) setPreview(data);
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(describeApiError(err, "Shot Lab", "Preview failed."));
      }
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <div className="min-h-0 flex-1 overflow-y-auto bg-gray-950 text-gray-100 lg:flex lg:flex-col lg:overflow-hidden">
      <header className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-gray-700 px-5 py-3">
        <h1 className="heading-page">Shot Lab</h1>
        <p className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-gray-300">
          {headerNotes.map((note) => (
            <span key={note} className="first:font-semibold first:text-emerald-300 last:text-amber-300">
              {note}
            </span>
          ))}
        </p>
      </header>
      <div className="min-h-0 flex-1 lg:grid lg:grid-cols-[24rem_minmax(0,1fr)]">
        {controls && <ScenarioForm controls={controls} busy={busy} onEdit={clearPreview} onRun={run} />}
        <section
          ref={output}
          aria-live="polite"
          aria-label="Shot Lab preview"
          className="min-w-0 p-5 lg:overflow-y-auto"
        >
          {error ? (
            <p role="alert" className="text-red-300">{error}</p>
          ) : !controls || busy ? (
            <p role="status">{busy ? "Simulating shots…" : "Loading controls…"}</p>
          ) : preview ? <Results preview={preview} /> : <QuickStart />}
        </section>
      </div>
    </div>
  );
}
