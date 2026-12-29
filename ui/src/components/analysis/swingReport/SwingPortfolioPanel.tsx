/**
 * Swing portfolio in the web app (#17826).
 *
 * Collects saved reports, lets the server build the page, and draws it with the same
 * renderer as the offline HTML file. No calculation happens here.
 */

import { useEffect, useId, useRef, useState } from 'react';
import { describeApiError } from '@/api/fetch';
import {
  exportSwingPortfolio,
  fetchSwingPortfolio,
  parseSwingDocument,
  portfolioOf,
  type ChosenReport,
  type SwingPortfolioPage,
} from '@/api/swingPortfolio';
import { Button } from '@/components/ui';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import { mountPortfolio } from './portfolioRenderer';

// The API refuses larger requests.
const LIMIT_MIB = 10;

function PortfolioView({ page }: { page: SwingPortfolioPage }) {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!root.current) return;
    const dark = document.documentElement.classList.contains('dark');
    return mountPortfolio(root.current, page, { dark });
  }, [page]);
  return <div ref={root} data-testid="swing-portfolio" className="min-w-0 scroll-mt-4" />;
}

export function SwingPortfolioPanel({ download = saveBlob }: { download?: BlobDownload }) {
  const inputId = useId();
  const baselineId = useId();
  const input = useRef<HTMLInputElement>(null);
  const request = useRef<AbortController | null>(null);
  const [files, setFiles] = useState<ChosenReport[]>([]);
  const [baseline, setBaseline] = useState(0);
  const [page, setPage] = useState<SwingPortfolioPage | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => () => request.current?.abort(), []);

  /** Run one job at a time; a newer one cancels it and discards its result. */
  async function run(job: (signal: AbortSignal) => Promise<void>) {
    request.current?.abort();
    const own = new AbortController();
    request.current = own;
    setBusy(true);
    setError('');
    try {
      await job(own.signal);
    } catch (err) {
      if (!own.signal.aborted) {
        setError(describeApiError(err, 'Swing report', 'The portfolio could not be built.'));
      }
    } finally {
      if (request.current === own) setBusy(false);
    }
  }

  function reset() {
    setFiles([]);
    setBaseline(0);
    setPage(null);
  }

  function choose(chosen: File[]) {
    reset();
    void run(async (signal) => {
      const size = chosen.reduce((total, file) => total + file.size, 0);
      if (size > LIMIT_MIB * 1024 * 1024) {
        throw new RangeError(
          `Choose reports of ${LIMIT_MIB} MiB or less in total, or use swing-report --html.`,
        );
      }
      const found = await Promise.all(
        chosen.map(async (file) => ({
          name: file.name,
          document: parseSwingDocument(file.name, await file.text()),
        })),
      );
      if (signal.aborted) return;
      setFiles(found);
      setBaseline(Math.max(0, found.findIndex(({ document }) => document.kind === 'swing')));
    });
  }

  function clear() {
    request.current?.abort();
    request.current = null;
    setBusy(false);
    setError('');
    reset();
    // Clear removes its own button.
    input.current?.focus();
  }

  const swings = files
    .map(({ name, document }, index) => ({ name, index, kind: document.kind }))
    .filter(({ kind }) => kind === 'swing');

  return (
    // Contain the visually hidden input, so focusing it cannot scroll the page shell.
    <details className="relative min-w-0 space-y-3 rounded-lg border border-token-border bg-surface p-4 text-sm text-token-text [overflow-wrap:anywhere]">
      <summary className="cursor-pointer font-semibold">Swing Portfolio</summary>
      <p className="text-token-muted">
        Choose one or more reports saved by the swing-report command, or one portfolio
        file. Build Portfolio sends them to the configured report service.
      </p>
      <input
        ref={input}
        type="file"
        multiple
        id={inputId}
        className="peer sr-only"
        accept=".json,application/json"
        onChange={({ currentTarget }) => {
          const chosen = Array.from(currentTarget.files ?? []);
          currentTarget.value = '';
          if (chosen.length) choose(chosen);
        }}
      />
      <label
        htmlFor={inputId}
        className="inline-flex min-h-11 cursor-pointer items-center rounded border border-token-border px-3 peer-focus-visible:ring-2"
      >
        Choose Swing Reports (JSON)
      </label>
      {error && <p role="alert">{error}</p>}
      <p role="status" className="text-token-muted">
        {busy ? 'Working…' : files.map(({ name }) => name).join(', ')}
      </p>
      {swings.length > 0 && files.length > 1 && (
        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor={baselineId}>Baseline Swing</label>
          <select
            id={baselineId}
            value={baseline}
            className="min-h-11 max-w-full rounded border border-token-border bg-surface px-2"
            onChange={(event) => {
              setBaseline(Number(event.target.value));
              setPage(null);
            }}
          >
            {swings.map(({ name, index }) => (
              <option key={index} value={index}>
                {name}
              </option>
            ))}
          </select>
        </div>
      )}
      {files.length > 0 && (
        <div className="flex flex-wrap gap-2">
          <Button
            disabled={busy}
            onClick={() =>
              void run(async (signal) => {
                const built = await fetchSwingPortfolio(portfolioOf(files, baseline), signal);
                if (!signal.aborted) setPage(built);
              })
            }
          >
            Build Portfolio
          </Button>
          <Button
            variant="secondary"
            disabled={busy}
            onClick={() =>
              void run(async (signal) => {
                const blob = await exportSwingPortfolio(portfolioOf(files, baseline), signal);
                if (!signal.aborted) download(blob, 'swing-portfolio.html');
              })
            }
          >
            Save Offline Page
          </Button>
          <Button variant="secondary" onClick={clear}>
            Clear Portfolio
          </Button>
        </div>
      )}
      {page && <PortfolioView page={page} />}
    </details>
  );
}
