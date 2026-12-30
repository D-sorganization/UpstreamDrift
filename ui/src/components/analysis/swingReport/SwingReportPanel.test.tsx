import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { ApiHttpError } from '@/api/fetch';
import * as api from '@/api/swingReport';
import { SwingReportPanel } from './SwingReportPanel';
import view from './fixtures/validFullView.json';

const doc = { schema_version: '1.0.0', report_id: view.report_id, data: 'private-value' };
const button = (name: string) => screen.getByRole('button', { name });
function open() {
  render(<SwingReportPanel />);
  fireEvent.click(screen.getByText('Swing Report ZIP'));
  return vi.spyOn(api, 'fetchSwingReportView').mockResolvedValue(view);
}

function choose(text = async () => JSON.stringify(doc), size = 80) {
  const file = { name: 'test.json', size, text };
  fireEvent.change(screen.getByLabelText('Choose Swing Report (JSON)'), { target: { files: [file] } });
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it('checks locally, reviews on request, counts eligible plots and clears the session', async () => {
  const fetch = open();
  choose();
  await screen.findByText('test.json');
  expect(fetch).not.toHaveBeenCalled();
  expect(screen.queryByText(/private-value/)).toBeNull();
  fireEvent.click(button('Review Report'));
  expect(await screen.findByText('2 of 2 available plots selected · 2 withheld')).toBeVisible();
  expect(fetch).toHaveBeenCalledWith(doc, expect.any(AbortSignal));
  expect(screen.getByText(doc.report_id)).toBeVisible();
  fireEvent.click(screen.getByLabelText('Custom Selection'));
  expect(screen.getByText('1 of 2 available plots selected · 2 withheld')).toBeVisible();
  expect(screen.getByText(/ZIP can still include other data series/)).toBeVisible();
  fireEvent.click(button('Clear Report'));
  expect(screen.queryByText(doc.report_id)).toBeNull();
  expect(screen.queryByText('test.json')).toBeNull();
});

it.each(['private-value', '[]', '{}', JSON.stringify({ ...doc, report_id: ' ' }),
  JSON.stringify({ ...doc, schema_version: '2.0.0' }), '{"schema_version":"1.0.0","report_id":"x","a":1e999}'])(
  'discards the old report when given invalid input %s', async (source) => {
    const fetch = open();
    choose();
    await screen.findByText('test.json');
    fireEvent.click(button('Review Report'));
    await screen.findByText(doc.report_id);
    choose(async () => source);
    expect(await screen.findByRole('alert')).toHaveTextContent(/swing-report-v1/);
    expect(screen.queryByText(/private-value/)).toBeNull();
    expect(screen.queryByText(doc.report_id)).toBeNull();
    expect(fetch).toHaveBeenCalledTimes(1);
  },
);

it('enforces the browser limit before reading', async () => {
  open();
  const read = vi.fn();
  choose(read, 10 * 1024 * 1024 + 1);
  expect(await screen.findByRole('alert')).toHaveTextContent('10 MiB');
  expect(read).not.toHaveBeenCalled();
});

it('invalidates unfinished reads on replacement and clear', async () => {
  const fetch = open();
  let finish!: (value: string) => void;
  const slow = () => new Promise<string>((resolve) => { finish = resolve; });
  choose(slow);
  choose();
  await screen.findByText('test.json');
  await act(async () => finish('broken'));
  expect(screen.queryByRole('alert')).toBeNull();
  choose(slow);
  fireEvent.click(button('Clear Report'));
  await act(async () => finish(JSON.stringify(doc)));
  expect(screen.queryByText('test.json')).toBeNull();
  expect(fetch).not.toHaveBeenCalled();
});

it('allows a deliberate retry without echoing validator input', async () => {
  const fetch = open().mockRejectedValueOnce(new ApiHttpError(422, 'private-value'));
  choose();
  await screen.findByText('test.json');
  fireEvent.click(button('Review Report'));
  expect(await screen.findByRole('alert')).not.toHaveTextContent('private-value');
  fireEvent.click(button('Retry Review'));
  expect(await screen.findByText(doc.report_id)).toBeVisible();
  expect(fetch).toHaveBeenCalledTimes(2);
});

it('keeps keyboard focus in place when a control replaces itself', async () => {
  open().mockRejectedValueOnce(new ApiHttpError(503, 'offline'));
  choose();
  await screen.findByText('test.json');
  const press = (name: string) => {
    button(name).focus();
    fireEvent.click(button(name));
  };
  press('Review Report');
  const review = screen.getByTestId('swing-report-review');
  expect(review).toHaveFocus();
  await screen.findByRole('alert');
  press('Retry Review');
  expect(review).toHaveFocus();
  await screen.findByText(doc.report_id);
  press('Clear Report');
  expect(screen.getByLabelText('Choose Swing Report (JSON)')).toHaveFocus();
});
