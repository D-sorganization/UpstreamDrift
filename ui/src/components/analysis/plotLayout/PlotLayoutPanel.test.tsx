import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/fetch';
import { saveBlob } from '@/utils/saveBlob';
import { BiomechanicsExplorer } from '../BiomechanicsExplorer';
import { MAX_BYTES } from './layout';
vi.mock('@/api/fetch', () => ({ apiFetch: vi.fn() }));
vi.mock('@/utils/saveBlob', () => ({ saveBlob: vi.fn() }));
vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  LineChart: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  Line: () => null,
  XAxis: () => null,
  YAxis: ({ domain }: { domain: (number | string)[] }) => (
    <span data-testid="scale">{domain.join('…')}</span>
  ),
  CartesianGrid: () => null,
  Tooltip: () => null,
  Legend: () => null,
  ReferenceLine: () => null,
}));
const result = {
  times: [0, 1, 2],
  source: 'private.avi',
  unavailable: {},
  events: { top: 1 },
  provenance: { world_frame: 'z', convention: 'SI' },
  channels: {
    turn: { values: [2, null, 50], unit: 'deg', definition: 'rotation', frame: 'world' },
    'foot.z': { values: [43, 15, 301], unit: 'N', definition: 'force', frame: 'world' },
  },
};
async function load() {
  vi.mocked(apiFetch).mockResolvedValue(result);
  render(<BiomechanicsExplorer />);
  fireEvent.click(screen.getByText('Load Recorded Biomechanics'));
  await screen.findByLabelText('Select turn');
  fireEvent.click(screen.getByText('Coaching layout'));
}
const change = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
const click = (label: string) => fireEvent.click(screen.getByLabelText(label));
const scales = () => screen.getAllByTestId('scale').map((node) => node.textContent);
function importDoc(doc: unknown, size = 150) {
  const text = vi.fn().mockResolvedValue(JSON.stringify(doc));
  fireEvent.change(screen.getByLabelText('Load plot layout'), {
    target: { files: [{ text, size }] },
  });
  return text;
}
afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

it('tracks clipping and gaps by unit and resets all overrides', async () => {
  await load();
  change('Y Maximum', '100');
  click('Separate scale for N');
  change('Maximum for N', '200');
  expect(scales()).toEqual(['2…100', '15…200']);
  expect(screen.getByText('1 missing · 0 clipped')).toBeInTheDocument();
  expect(screen.getByText('0 missing · 1 clipped')).toBeInTheDocument();
  change('Minimum for N', '300');
  expect(scales()).toEqual(['2…100', 'auto…auto']);
  expect(screen.getByRole('alert')).toHaveTextContent(/minimum/i);
  fireEvent.click(screen.getByText('Reset scales'));
  expect(scales()).toEqual(['auto…auto', 'auto…auto']);
});

it('exports without samples, then restores colors, events, channels and ranges locally', async () => {
  await load();
  click('Separate scale for deg');
  change('Minimum for deg', '-10');
  click('Select foot.z');
  change('Color for turn', '#aabbcc');
  click('Show Events');
  fireEvent.click(screen.getByText('Save layout'));
  const [file, name] = vi.mocked(saveBlob).mock.calls[0];
  expect(name).toBe('biomechanics-layout.json');
  const json = await new Promise<string>((resolve) => {
    const f = new FileReader();
    f.onload = () => resolve(String(f.result));
    f.readAsText(file);
  });
  expect(json).not.toContain('private.avi');
  fireEvent.click(screen.getByText('Reset scales'));
  click('Select foot.z');
  change('Color for turn', '#333333');
  click('Show Events');
  importDoc(JSON.parse(json));
  await waitFor(() => expect(screen.getByLabelText('Select foot.z')).not.toBeChecked());
  expect(screen.getByLabelText('Color for turn')).toHaveValue('#aabbcc');
  expect(screen.getByLabelText('Show Events')).not.toBeChecked();
  expect(scales()).toEqual(['-10…50']);
  expect(apiFetch).toHaveBeenCalledTimes(2);
  click('Select foot.z');
  fireEvent.click(screen.getByText('Save layout'));
  await waitFor(() => expect(saveBlob).toHaveBeenCalledTimes(2));
});

it('rejects invalid and oversized layouts atomically', async () => {
  await load();
  click('Select foot.z');
  change('Y Minimum', '-85');
  importDoc({ version: 2 });
  expect(await screen.findByRole('alert')).toHaveTextContent(/layout/i);
  const read = importDoc({}, MAX_BYTES + 1);
  await screen.findByText(/256 KiB/);
  expect(read).not.toHaveBeenCalled();
  expect(screen.getByLabelText('Select foot.z')).not.toBeChecked();
  expect(scales()).toEqual(['-85…50']);
});

it('drops degree bounds only after a successful unit change', async () => {
  await load();
  change('Y Maximum', '90');
  click('Separate scale for N');
  change('Maximum for N', '305');
  vi.mocked(apiFetch).mockRejectedValueOnce(new Error('offline'));
  change('Angle Units', 'rad');
  await screen.findByText('offline');
  expect(screen.getByLabelText('Angle Units')).toHaveValue('deg');
  expect(scales()).toEqual(['2…90', '15…305']);
  vi.mocked(apiFetch).mockResolvedValueOnce({
    ...result,
    channels: { ...result.channels, turn: { ...result.channels.turn, unit: 'rad' } },
  });
  change('Angle Units', 'rad');
  await waitFor(() => expect(screen.getByLabelText('Angle Units')).toHaveValue('rad'));
  expect(scales()).toEqual(['auto…auto', '15…305']);
});
