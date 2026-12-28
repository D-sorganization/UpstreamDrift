import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { BiomechanicsExplorer } from '../BiomechanicsExplorer';

function file(values: (number | null)[], unit = 'deg') {
  return new File(
    [
      JSON.stringify({
        times: [1, 1.02, 1.04],
        events: { top: 0, impact: 1 },
        channels: { elbow: { values, unit, definition: 'Included angle', frame: 'left arm' } },
        provenance: {
          source: 'optical',
          calibration_id: 'lab A',
          world_frame: 'Z up',
          convention: 'native',
        },
      }),
    ],
    'recording.json',
  );
}
function set(label: string, ...files: File[]) {
  fireEvent.change(screen.getByLabelText(label), { target: { files } });
}
async function start() {
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByRole('button', { name: 'Session Map' }));
  set('Map Reference', file([20, 21, 22]));
  await screen.findByLabelText('Session Attempts');
}
const confirm = () => screen.getByRole('checkbox', { name: /verified/i });

it('shows the event support and both readings only after review, with keyboard navigation', async () => {
  const network = vi.spyOn(globalThis, 'fetch');
  try {
    await start();
    set('Session Attempts', file([30, 24, null]), file([10, 6, 7]), file([30, 25, 24], 'rad'));
    expect(await screen.findByText(/incompatible channel/)).toBeInTheDocument();
    expect(screen.queryByRole('table')).toBeNull();
    fireEvent.click(confirm());
    const grid = screen.getByRole('table');
    const initial = within(grid).getByRole('button', { name: /Attempt 1, 0 ms, \+3 deg/ });
    expect(initial).toHaveAttribute('tabindex', '0');
    expect(screen.getByRole('status')).toHaveTextContent('2 of 3');
    fireEvent.keyDown(initial, { key: 'ArrowRight' });
    expect(screen.getByRole('status')).toHaveTextContent('Missing observation');
    expect(document.activeElement).toHaveAccessibleName(/Attempt 1, 20 ms/);
    fireEvent.keyDown(document.activeElement!, { key: 'ArrowDown' });
    const detail = screen.getByRole('status');
    expect(detail).toHaveTextContent('Reference 22 deg');
    expect(detail).toHaveTextContent('Attempt 2 7 deg');
    expect(detail).toHaveTextContent('−15 deg');
    fireEvent.change(screen.getByLabelText('Map Event'), { target: { value: 'top' } });
    expect(confirm()).not.toBeChecked();
    expect(screen.queryByRole('table')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Session Map' }));
    fireEvent.click(screen.getByRole('button', { name: 'Session Map' }));
    expect(screen.queryByLabelText('Session Attempts')).toBeNull();
    expect(network).not.toHaveBeenCalled();
  } finally {
    network.mockRestore();
  }
});

it('does not reinstate stale attempts after a faster replacement or a read error', async () => {
  await start();
  let resolve!: (s: string) => void;
  const slow = file([1, 2, 3]);
  const original = await slow.text();
  const pending = new Promise<string>((r) => {
    resolve = r;
  });
  slow.text = () => pending;
  set('Session Attempts', slow);
  set('Session Attempts', file([50, 50, 50]));
  await screen.findByRole('checkbox', { name: /verified/i });
  fireEvent.click(confirm());
  await act(async () => {
    resolve(original);
    await pending;
  });
  expect(screen.getByRole('status')).toHaveTextContent('+29 deg');
  set('Session Attempts', ...Array(31).fill(slow));
  expect(await screen.findByRole('alert')).toHaveTextContent(/30/);
  expect(screen.queryByRole('table')).toBeNull();
});

it('allows changing spacing and tolerance without reloading and clears stale output immediately', async () => {
  await start();
  set('Session Attempts', file([23, 21, 22]));
  await screen.findByRole('checkbox', { name: /verified/i });
  fireEvent.click(confirm());
  fireEvent.change(screen.getByLabelText('Column Spacing'), { target: { value: '100' } });
  fireEvent.change(screen.getByLabelText('Timing Tolerance'), { target: { value: '0' } });
  expect(screen.getByRole('status')).toHaveTextContent('0 deg');
  expect(screen.getByRole('button', { name: /Attempt 1, 100 ms/ })).toHaveAccessibleName(/Outside/);
  set('Map Reference', new File(['{}'], 'missing.json'));
  expect(screen.queryByRole('table')).toBeNull();
  expect(await screen.findByRole('alert')).toHaveTextContent(/GolfMetrics/);
});

it('distinguishes a completely unsupported session from zero differences', async () => {
  await start();
  set('Session Attempts', file([null, null, null]));
  await screen.findByRole('checkbox', { name: /verified/i });
  fireEvent.click(confirm());
  expect(screen.getByText(/No supported comparisons/)).toBeInTheDocument();
  expect(screen.queryByText(/±0/)).toBeNull();
  set('Session Attempts', file([20, 21, 22]));
  await screen.findByRole('checkbox', { name: /verified/i });
  fireEvent.click(confirm());
  expect(screen.getByText(/All supported differences are zero/)).toBeInTheDocument();
});
