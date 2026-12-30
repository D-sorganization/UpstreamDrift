/**
 * Swing report Full/Custom dialog (issue #12330).
 *
 * Web parity with the canonical PyQt `SwingReportDialog` (#12329). It shows
 * the server-validated `ReportViewModel` rows (text only): withheld plots are
 * disabled with a "Not Validated" label and their reason, advertised plots
 * show their uncertainty, and Export downloads the S4 package for the Full
 * report or the Custom selection. It imports no engine code.
 */

import { ApiHttpError, describeApiError } from '@/api/fetch';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui';
import { PlotChoices } from './PlotChoices';
import {
  assertSwingReportDocument,
  exportSwingReport,
  fetchSwingReportView,
  type SwingReportMode,
  type SwingReportPlotRow,
  type SwingReportViewResponse,
} from '@/api/swingReport';
import { enabledPlotIds, selectedPlotIds, toggleCustomPlot } from './swingReportSelection';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';

export interface SwingReportDialogProps {
  /** A `swing-report-v1` document; the server validates it before display. */
  report: unknown;
  /** Saves the exported package; injectable like the PyQt directory chooser. */
  download?: BlobDownload;
}

interface PlotRowProps {
  row: SwingReportPlotRow;
  checked: boolean;
  locked: boolean;
  onToggle: (plotId: string, checked: boolean) => void;
}

function PlotRowItem({ row, checked, locked, onToggle }: PlotRowProps) {
  const id = `swing-report-plot-${row.plot_id}`;
  return (
    <li className="py-1">
      <label htmlFor={id} className="flex min-h-11 items-center gap-2 text-sm text-token-text" title={row.detail}>
        <input
          id={id}
          data-testid={id}
          type="checkbox"
          checked={checked}
          disabled={!row.enabled || locked}
          onChange={(e) => onToggle(row.plot_id, e.target.checked)}
        />
        {`${row.title} [${row.status_label}]`}
      </label>
      {row.detail && (
        <p data-testid={`swing-report-detail-${row.plot_id}`} className="ml-6 text-xs text-token-muted">
          {row.detail}
        </p>
      )}
    </li>
  );
}

export function SwingReportDialog(props: SwingReportDialogProps) {
  const [attempt, setAttempt] = useState(0);
  const frame = useRef<HTMLDivElement>(null);
  // The button that starts a review or a retry leaves the page. Keep the
  // keyboard position beside the result that replaces it.
  useEffect(() => frame.current?.focus(), [props.report, attempt]);
  return (
    <div ref={frame} tabIndex={-1} className="outline-none" data-testid="swing-report-review">
      <Review {...props} attempt={attempt} retry={() => setAttempt((n) => n + 1)} />
    </div>
  );
}

function Review({
  report,
  download = saveBlob,
  attempt,
  retry,
}: SwingReportDialogProps & { attempt: number; retry: () => void }) {
  const [review, setReview] = useState<{
    view: SwingReportViewResponse;
    signal: AbortSignal;
  } | null>(null);
  const [mode, setMode] = useState<SwingReportMode>('full');
  const [custom, setCustom] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Invalidate the previous session at commit, before any new controls can
  // be used. Two revisions can share an ID, so check the signal on completion.
  useLayoutEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setReview(null);
    setError(null);
    setBusy(false);
    setMode('full');
    // StrictMode can immediately dispose of the first mount. Check again
    // before sending any private document, even if fetch ignores cancellation.
    async function validate() {
      await Promise.resolve();
      if (signal.aborted) return;
      try {
        const view = await fetchSwingReportView(report, signal);
        if (signal.aborted) return;
        assertSwingReportDocument(report);
        if (view.report_id !== report.report_id) {
          throw new Error('The service returned a different report.');
        }
        setReview({ view, signal });
        setCustom(view.default_custom_ids);
      } catch (err) {
        if (signal.aborted) return;
        // A validator's HTTP detail may quote measurements from rejected input.
        setError(err instanceof ApiHttpError
          ? `Report validation failed (HTTP ${err.status}). Check the file or retry.`
          : describeApiError(err, 'Swing report', 'Could not open this report.'));
      }
    }
    void validate();
    return () => controller.abort();
  }, [report, attempt]);

  if (!review) {
    if (!error) return <p role="status">Loading report...</p>;
    return (
      <div className="space-y-2">
        <p role="alert">{error}</p>
        <Button onClick={retry}>Retry Review</Button>
      </div>
    );
  }
  const { signal, view } = review;
  const available = enabledPlotIds(view.rows).length;
  const selected = selectedPlotIds(view.rows, mode, custom);
  const onToggle = (plotId: string, checked: boolean) =>
    setCustom((prev) => toggleCustomPlot(view.rows, prev, plotId, checked));

  const onExport = async () => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      const packageBlob = await exportSwingReport(report, mode, selected, signal);
      if (!signal.aborted) download(packageBlob, view.package_filename);
    } catch (err) {
      if (!signal.aborted) setError(describeApiError(err, 'Swing report', 'Export failed.'));
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  };

  return (
    <section aria-label="Swing Report" className="flex flex-col gap-3">
      <h2 className="text-lg font-semibold text-token-text">Swing Report</h2>
      <p className="font-mono text-xs">{view.report_id}</p>
      <fieldset disabled={busy} className="flex min-w-0 flex-wrap gap-3 text-sm text-token-text">
        <legend className="sr-only">Plots to include</legend>
        {(['full', 'custom'] as const).map((m) => (
          <label key={m} className="flex min-h-11 items-center gap-1">
            <input type="radio" name="swing-report-mode" checked={mode === m} onChange={() => setMode(m)} />
            {m === 'full' ? 'Full Report' : 'Custom Selection'}
          </label>
        ))}
      </fieldset>
      <p role="status" className="text-sm font-medium">
        {selected.length} of {available} available plots selected · {view.rows.length - available} withheld
      </p>
      <p className="text-xs text-token-muted">
        Custom changes the plots. The ZIP can still include other data series.
        Review the archive before sharing.
      </p>
      <ul className="divide-y divide-token-border">
        {view.rows.map((row) => (
          <PlotRowItem
            key={row.plot_id}
            row={row}
            checked={selected.includes(row.plot_id)}
            locked={busy || mode === 'full'}
            onToggle={onToggle}
          />
        ))}
      </ul>
      {error && <p role="alert" className="text-sm text-red-400">{error}</p>}
      <Button
        onClick={onExport}
        // A disabled button loses keyboard focus, so a running export only ignores presses.
        aria-disabled={busy || undefined}
        disabled={selected.length === 0}
        disabledReason="Select at least one plot"
      >
        {busy ? 'Preparing ZIP…' : 'Export ZIP'}
      </Button>
      <PlotChoices
        key={view.report_id} view={view} selected={selected} busy={busy} download={download}
        apply={(ids) => { setCustom(ids); setMode('custom'); }}
      />
    </section>
  );
}
