/**
 * Swing portfolio client (#17826).
 *
 * The browser only collects saved reports. The server validates them, compares them
 * and returns either the page data or the same page as one offline HTML file.
 */

import { apiFetch, apiFetchBlob } from './fetch';
import type { SwingPortfolioPage } from './generated/types';

export type { SwingPortfolioPage };

/** A report or portfolio document; the server checks the full contract. */
export type SwingDocument = Record<string, unknown> & { kind: string };

export interface ChosenReport {
  name: string;
  document: SwingDocument;
}

const TIMEOUT_MS = 120_000;

/** Read one JSON file as a report, or explain why it is not one. */
export function parseSwingDocument(name: string, source: string): SwingDocument {
  let value: unknown;
  try {
    value = JSON.parse(source);
  } catch {
    throw new TypeError(`${name} is not a JSON file.`);
  }
  const { kind } = (value ?? {}) as Partial<SwingDocument>;
  if (kind !== 'swing' && kind !== 'averaged' && kind !== 'portfolio') {
    throw new TypeError(`${name} is not a swing report. Save one with swing-report --out.`);
  }
  return value as SwingDocument;
}

/**
 * Combine chosen files into one portfolio. The baseline swing is compared with every
 * other report. A single portfolio file is used as it is.
 */
export function portfolioOf(files: readonly ChosenReport[], baseline: number): SwingDocument {
  if (files.length === 1 && files[0].document.kind === 'portfolio') return files[0].document;
  if (files.some(({ document }) => document.kind === 'portfolio')) {
    throw new RangeError('Choose either one portfolio or a set of reports.');
  }
  if (files[baseline]?.document.kind !== 'swing') {
    throw new RangeError('The baseline must be a swing.');
  }
  const ids = files.map((_, index) => `report-${index + 1}`);
  return {
    kind: 'portfolio',
    schema_version: '1.0.0',
    title: 'Swing Portfolio',
    reports: files.map(({ document }, index) => ({
      id: ids[index],
      report: document,
      video: null,
    })),
    comparisons: ids
      .filter((_, index) => index !== baseline)
      .map((id) => ({ baseline: ids[baseline], comparison: id, pairing: null })),
    what_if: { dispersion: null, sensitivity: null },
  };
}

export async function fetchSwingPortfolio(
  document: SwingDocument,
  signal?: AbortSignal,
): Promise<SwingPortfolioPage> {
  const page = await apiFetch<SwingPortfolioPage>('/api/swing-report/portfolio', {
    method: 'POST',
    body: JSON.stringify({ document }),
    timeoutMs: TIMEOUT_MS,
    signal,
  });
  if (page?.kind !== 'portfolio_page') throw new TypeError('Malformed swing portfolio page');
  return page;
}

export async function exportSwingPortfolio(
  document: SwingDocument,
  signal?: AbortSignal,
): Promise<Blob> {
  const blob = await apiFetchBlob('/api/swing-report/portfolio/html', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ document }),
    timeoutMs: TIMEOUT_MS,
    signal,
  });
  if (!blob.size || blob.type.split(';')[0] !== 'text/html') {
    throw new TypeError('The report service did not return an HTML page.');
  }
  return blob;
}
