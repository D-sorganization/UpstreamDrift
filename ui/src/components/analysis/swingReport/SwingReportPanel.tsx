import { useId, useRef, useState } from 'react';
import { assertSwingReportDocument, type SwingReportDocument } from '@/api/swingReport';
import { Button } from '@/components/ui';
import { SwingReportDialog } from './SwingReportDialog';

type Selection =
  | { phase: 'empty' | 'reading' }
  | { phase: 'error'; message: string }
  | { phase: 'ready' | 'review'; fileName: string; report: SwingReportDocument };

// Bound the browser's synchronous JSON parsing work. Scientific validation
// and plot eligibility remain the report service's responsibility.
const LIMIT_MIB = 10;

function parseFile(source: string): SwingReportDocument {
  const report: unknown = JSON.parse(source, (_, value: unknown) => {
    // JSON.stringify would silently change an overflowing measurement to null.
    if (typeof value === 'number' && !Number.isFinite(value)) throw new RangeError();
    return value;
  });
  assertSwingReportDocument(report);
  if (report.schema_version !== '1.0.0' || !String(report.report_id).trim()) {
    throw new TypeError();
  }
  return report;
}

export function SwingReportPanel() {
  const inputId = useId();
  const input = useRef<HTMLInputElement>(null);
  const generation = useRef(0);
  const [selection, setSelection] = useState<Selection>({ phase: 'empty' });

  function clear() {
    generation.current++;
    setSelection({ phase: 'empty' });
    // Clear removes its own button.
    input.current?.focus();
  }

  async function choose(file: File) {
    const request = ++generation.current;
    if (file.size > LIMIT_MIB * 1024 * 1024) {
      setSelection({ phase: 'error', message: `Choose a report of ${LIMIT_MIB} MiB or less.` });
      return;
    }
    setSelection({ phase: 'reading' });
    try {
      const source = await file.text();
      if (request !== generation.current) return;
      setSelection({ phase: 'ready', fileName: file.name, report: parseFile(source) });
    } catch {
      if (request !== generation.current) return;
      setSelection({ phase: 'error', message: 'Choose a readable swing-report-v1 JSON file.' });
    }
  }

  return (
    // Contain the visually hidden input, so focusing it cannot scroll the page shell.
    <details className="relative min-w-0 space-y-3 rounded-lg border border-token-border bg-surface p-4 text-sm text-token-text [overflow-wrap:anywhere]">
      <summary className="cursor-pointer font-semibold">Swing Report ZIP</summary>
      <p className="text-token-muted">
        Choose a swing-report-v1 file for a local format check. Review Report sends the
        entire file contents to the configured report service for validation. Export
        sends them again with your plot selection.
      </p>
      <input
        ref={input}
        type="file"
        id={inputId}
        className="peer sr-only"
        accept=".json,application/json"
        onChange={({ currentTarget }) => {
          const file = currentTarget.files?.[0];
          currentTarget.value = '';
          if (file) void choose(file);
        }}
      />
      <label
        htmlFor={inputId}
        className="inline-flex min-h-11 cursor-pointer items-center rounded border border-token-border px-3 peer-focus-visible:ring-2"
      >
        Choose Swing Report (JSON)
      </label>
      {selection.phase === 'error' && <p role="alert">{selection.message}</p>}
      <p role="status" className="text-token-muted">
        {selection.phase === 'reading' && 'Checking file…'}
        {(selection.phase === 'ready' || selection.phase === 'review') && selection.fileName}
      </p>
      {selection.phase !== 'empty' && (
        <div className="flex flex-wrap gap-2">
          {selection.phase === 'ready' && (
            <Button onClick={() => setSelection({ ...selection, phase: 'review' })}>
              Review Report
            </Button>
          )}
          <Button variant="secondary" onClick={clear}>Clear Report</Button>
        </div>
      )}
      {selection.phase === 'review' && <SwingReportDialog report={selection.report} />}
    </details>
  );
}
