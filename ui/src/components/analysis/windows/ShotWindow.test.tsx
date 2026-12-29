import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, it, expect, vi } from 'vitest';
import { ShotWindow } from './ShotWindow';
import { saveBlob } from '@/utils/saveBlob';
vi.mock('@/utils/saveBlob', () => ({ saveBlob: vi.fn() }));
afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});
const rows = [
  { speed: 0, carry: 100, club: 'A', spin: 10 },
  { speed: 1, carry: 110, club: 'A', spin: 20 },
  { speed: 2, carry: 120, club: 'B', spin: 30 },
  { speed: null, carry: 121, club: 'A', spin: 40 },
];
const props = {
  records: rows,
  numeric: ['speed', 'carry', 'spin'],
  groups: ['club'],
  treated: false,
};
function set(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
}
function limits() {
  for (const [i, label] of ['X minimum', 'X maximum', 'Y minimum', 'Y maximum'].entries())
    set(label, ['0', '1', '95', '110'][i]);
}
it('uses active rows, includes exact endpoints, and navigates observations without crossing gaps', async () => {
  render(<ShotWindow {...props} />);
  fireEvent.click(screen.getByText('Coaching Window'));
  await screen.findByLabelText('Horizontal');
  expect(screen.getByText(/3 pairs · 1 skipped/)).toBeVisible();
  limits();
  expect(screen.getByText('2 of 3 inside · 66.7%')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Next pair' }));
  expect(screen.getByText('Row 2 · 1 × 110')).toBeVisible();
  set('Separate by', 'club');
  set('Group', 'A');
  expect(screen.getByText('2 of 2 inside · 100.0%')).toBeVisible();
  fireEvent.click(screen.getByText('Skipped rows (1)'));
  expect(screen.getByText('Row 4 · missing X')).toBeVisible();
  fireEvent.click(screen.getByText('Save window JSON'));
  await waitFor(() =>
    expect(saveBlob).toHaveBeenCalledWith(expect.any(Blob), 'coaching-window.json'),
  );
  set('Horizontal', 'spin');
  expect(screen.getByLabelText('X maximum')).toHaveValue(null);
  expect(screen.queryByText(/inside ·/)).toBeNull();
});
it('clears goals on data replacement and warns about incomplete limits', async () => {
  const { rerender } = render(<ShotWindow {...props} />);
  fireEvent.click(screen.getByText('Coaching Window'));
  await screen.findByLabelText('Horizontal');
  set('X maximum', '1');
  expect(screen.getByRole('alert')).toHaveTextContent('Complete all four');
  expect(screen.getByText('Save window JSON')).toBeDisabled();
  limits();
  rerender(<ShotWindow {...props} records={rows.slice(1)} treated />);
  expect(screen.getByLabelText('X maximum')).toHaveValue(null);
  expect(screen.getByText(/Treated · 2 pairs · 1 skipped/)).toBeVisible();
});
it('requires a vendor choice without blocking access to the controls', async () => {
  render(
    <ShotWindow
      {...props}
      records={rows.map((r, i) => ({ ...r, monitor_vendor: i % 2 ? 'Vendor B' : 'Vendor A' }))}
      groups={['monitor_vendor']}
    />,
  );
  fireEvent.click(screen.getByText('Coaching Window'));
  await screen.findByLabelText('Horizontal');
  expect(screen.getByRole('alert')).toHaveTextContent('monitor_vendor');
  set('Separate by', 'monitor_vendor');
  set('Group', 'Vendor A');
  expect(screen.getByText(/2 pairs · 0 skipped/)).toBeVisible();
});

it('keeps a literal category separate from a typed numeric value with a matching display label', async () => {
  const data = rows.map((r, i) => ({ ...r, club: i === 0 ? 1 : '1 (number)' }));
  render(<ShotWindow {...props} records={data} />);
  fireEvent.click(screen.getByText('Coaching Window'));
  await screen.findByLabelText('Horizontal');
  set('Separate by', 'club');
  const groups = screen.getByLabelText('Group') as HTMLSelectElement;
  expect(groups.options).toHaveLength(2);
  expect(screen.getByText(/1 pair · 0 skipped/)).toBeVisible();
  set('Group', groups.options[1].value);
  expect(screen.getByText(/2 pairs · 1 skipped/)).toBeVisible();
});

it('labels the active axes and discloses clipped goals beside the plot', async () => {
  render(<ShotWindow {...props} />);
  fireEvent.click(screen.getByText('Coaching Window'));
  await screen.findByLabelText('Horizontal');
  limits();
  expect(screen.getByText('X · speed')).toBeVisible();
  expect(screen.getByText('Y · carry')).toBeVisible();
  expect(screen.getByText(/limits extend beyond/i)).toBeVisible();
  set('Y minimum', '100');
  expect(screen.queryByText(/limits extend beyond/i)).toBeNull();
});

it('keeps compact ticks distinct for a small spread around a large baseline', async () => {
  const records = rows.map((r, i) => ({ ...r, speed: 1000 + i * 0.001 }));
  render(<ShotWindow {...props} records={records} />);
  fireEvent.click(screen.getByText('Coaching Window'));
  const svg = await screen.findByRole('img');
  const labels = Array.from(svg.querySelectorAll('text'))
    .filter((_, i) => i % 2 === 1)
    .map((t) => t.textContent);
  expect(new Set(labels).size).toBe(5);
  expect(screen.getByText(/X ticks start at 1000/)).toBeVisible();
});
