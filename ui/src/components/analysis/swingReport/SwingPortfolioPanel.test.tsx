import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as api from '@/api/swingPortfolio';
import { SwingPortfolioPanel } from './SwingPortfolioPanel';
import page from './fixtures/portfolioPage.json';

const built = page as unknown as api.SwingPortfolioPage;
const button = (name: string) => screen.getByRole('button', { name });

function file(name: string, content: unknown, size = 100) {
  const text = typeof content === 'string' ? content : JSON.stringify(content);
  return { name, size, text: async () => text };
}

function choose(...files: object[]) {
  fireEvent.change(screen.getByLabelText('Choose Swing Reports (JSON)'), { target: { files } });
}

const download = vi.fn();

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  render(<SwingPortfolioPanel download={download} />);
  fireEvent.click(screen.getByText('Swing Portfolio'));
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  download.mockReset();
});

it('builds a portfolio around the chosen baseline and draws it', async () => {
  const fetch = vi.spyOn(api, 'fetchSwingPortfolio').mockResolvedValue(built);
  choose(
    file('average.json', { kind: 'averaged' }),
    file('a.json', { kind: 'swing', label: 'A' }),
    file('b.json', { kind: 'swing', label: 'B' }),
  );
  const baseline = await screen.findByLabelText('Baseline Swing');
  expect(baseline).toHaveValue('1');
  expect(fetch).not.toHaveBeenCalled();
  fireEvent.change(baseline, { target: { value: '2' } });
  fireEvent.click(button('Build Portfolio'));
  expect(await screen.findByText('Swing Cards')).toBeVisible();
  const document = fetch.mock.calls[0][0] as unknown as typeof page;
  expect(document.reports.map(({ report }) => report)).toEqual([
    { kind: 'averaged' },
    { kind: 'swing', label: 'A' },
    { kind: 'swing', label: 'B' },
  ]);
  expect(document.comparisons).toEqual([
    { baseline: 'report-3', comparison: 'report-1', pairing: null },
    { baseline: 'report-3', comparison: 'report-2', pairing: null },
  ]);
  fireEvent.click(button('Clear Portfolio'));
  expect(screen.queryByText('Swing Cards')).toBeNull();
});

it('sends a saved portfolio unchanged and saves the offline page', async () => {
  const html = new Blob(['<!doctype html>'], { type: 'text/html' });
  const save = vi.spyOn(api, 'exportSwingPortfolio').mockResolvedValue(html);
  const saved = { kind: 'portfolio', title: 'Mine' };
  choose(file('portfolio.json', saved));
  fireEvent.click(await screen.findByRole('button', { name: 'Save Offline Page' }));
  await vi.waitFor(() => expect(download).toHaveBeenCalledWith(html, 'swing-portfolio.html'));
  expect(save).toHaveBeenCalledWith(saved, expect.any(AbortSignal));
});

it.each([
  [[file('x.json', 'nope')], /x\.json is not a JSON file/],
  [[file('x.json', 'null')], /x\.json is not a swing report/],
  [[file('x.json', { kind: 'capture' })], /x\.json is not a swing report/],
  [[file('x.json', { kind: 'swing' }, 11 * 1024 * 1024)], /10 MiB or less/],
])('explains a file it cannot use %#', async (files, message) => {
  choose(...files);
  expect(await screen.findByRole('alert')).toHaveTextContent(message);
  expect(screen.queryByRole('button', { name: 'Build Portfolio' })).toBeNull();
});

it('refuses a set without a swing and shows what the server says', async () => {
  choose(file('average.json', { kind: 'averaged' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Build Portfolio' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('The baseline must be a swing.');
  vi.spyOn(api, 'fetchSwingPortfolio').mockRejectedValue(new Error('schema_version is wrong'));
  choose(file('a.json', { kind: 'swing' }));
  await screen.findByText('a.json');
  fireEvent.click(button('Build Portfolio'));
  expect(await screen.findByRole('alert')).toHaveTextContent('schema_version is wrong');
});
