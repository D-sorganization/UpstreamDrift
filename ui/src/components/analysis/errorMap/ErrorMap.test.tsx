import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, it, expect, vi } from 'vitest';
import { launcherFetch } from '@/api/launcherFetch';
import { ErrorMap } from './ErrorMap';
vi.mock('@/api/launcherFetch', () => ({ launcherFetch: vi.fn() }));
const sample = {
  schema_version: 'marker-error-map/1',
  id: 'case/a',
  layout: 'legacy',
  time_s: [-0.1, 0.1, 0.2],
  marker_names: ['Hand', 'Grip', 'Elbow'],
  distances_m: [
    [0, null, null],
    [0.04, 0, null],
    [0.03, 0.03, null],
  ],
  frame_rms_m: [0, Math.sqrt(0.0008), 0.03],
};
beforeEach(() => {
  vi.mocked(launcherFetch).mockReset();
});
const panel = (id = sample.id) => <ErrorMap key={id} runId={id} verdict="RETRACTED" />;
async function start(change: object = {}) {
  vi.mocked(launcherFetch).mockResolvedValueOnce(Response.json({ ...sample, ...change }));
  const user = userEvent.setup();
  const mounted = render(panel());
  expect(launcherFetch).not.toHaveBeenCalled();
  await user.click(screen.getByRole('button', { name: /Inspect marker errors/i }));
  await screen.findByRole('slider', { name: 'Recorded frame' });
  return { user, mounted };
}
it('loads on demand, jumps to distinct peaks and steps through missing values', async () => {
  const { user } = await start();
  expect(launcherFetch).toHaveBeenCalledWith(
    expect.stringContaining('case%2Fa/error-map'),
    expect.objectContaining({ signal: expect.any(AbortSignal) }),
  );
  expect(screen.getByText(/RETRACTED/)).toBeInTheDocument();
  const slider = screen.getByRole('slider', { name: 'Recorded frame' });
  await user.click(screen.getByRole('button', { name: /Largest frame RMS/i }));
  expect(slider).toHaveValue('2');
  await user.click(screen.getByRole('button', { name: /Largest distance/i }));
  expect(slider).toHaveValue('1');
  await user.click(screen.getByRole('button', { name: /Select Grip/ }));
  await user.click(screen.getByRole('button', { name: /Marker peak/i }));
  expect(slider).toHaveValue('2');
  fireEvent.change(slider, { target: { value: '0' } });
  expect(screen.getByRole('status')).toHaveTextContent('Grip · unobserved');
  await user.click(screen.getByRole('button', { name: /Select Elbow/ }));
  expect(screen.getByRole('button', { name: /Marker peak/i })).toBeDisabled();
  await user.click(screen.getByText(/Map options/));
  await user.selectOptions(screen.getByLabelText('Cell statistic'), 'rms');
  await user.selectOptions(screen.getByLabelText('Color ceiling'), '50');
  expect(slider).toHaveValue('0');
});
it('flags all-zero fits and removes their results upon a change of run', async () => {
  const { mounted } = await start({
    distances_m: [[0, null, null]],
    time_s: [0],
    frame_rms_m: [0],
  });
  expect(screen.getByText(/All observed distances are zero/i)).toBeInTheDocument();
  mounted.rerender(panel('b'));
  expect(screen.queryByRole('slider')).not.toBeInTheDocument();
});
it('distinguishes no support from zero', async () => {
  vi.mocked(launcherFetch).mockResolvedValue(
    Response.json({
      ...sample,
      distances_m: [[null, null, null]],
      time_s: [0],
      frame_rms_m: [null],
    }),
  );
  render(panel());
  await userEvent.click(screen.getByRole('button', { name: /Inspect marker errors/i }));
  expect(await screen.findByText(/No observed pairs/i)).toBeInTheDocument();
});
it('cancels hidden work and never shows untrusted response details', async () => {
  vi.mocked(launcherFetch)
    .mockReturnValueOnce(new Promise(() => {}))
    .mockResolvedValueOnce(new Response('path-secret', { status: 422 }));
  render(panel());
  const toggle = screen.getByRole('button', { name: /Inspect marker errors/i });
  await userEvent.click(toggle);
  await userEvent.click(toggle);
  expect(vi.mocked(launcherFetch).mock.calls[0][1]?.signal?.aborted).toBe(true);
  await userEvent.click(toggle);
  await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent(/unavailable/i));
  expect(screen.queryByText(/path-secret/)).not.toBeInTheDocument();
});
