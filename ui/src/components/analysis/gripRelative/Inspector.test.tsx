import { it, vi, expect, beforeEach } from 'vitest';
import userEvent from '@testing-library/user-event';
import { render, fireEvent, screen, waitFor } from '@testing-library/react';
import { apiFetch } from '@/api/fetch';
import { GripSession } from './GripSession';
vi.mock('@/api/fetch', () => ({ apiFetch: vi.fn() }));
const request = vi.mocked(apiFetch);
const first = {
  offset_m: 0,
  angle_rad: 0,
  axial_m: 0,
  transverse_m: 0,
  head_rms_m: 0,
  grip_rms_m: 0,
  time_s: 0.1,
};
const table = {
  schema_version: 'grip-relative/1',
  reference: 0,
  span_m: 0.9,
  samples: [
    first,
    { ...first, time_s: 0.11, offset_m: 0.006, transverse_m: 0.006, angle_rad: 0.1 },
    {
      ...first,
      time_s: 0.12,
      offset_m: null,
      axial_m: null,
      transverse_m: null,
      angle_rad: null,
      grip_rms_m: null,
    },
    { ...first, time_s: 0.13, offset_m: 0.005, axial_m: -0.005, angle_rad: 0.2 },
  ],
};
beforeEach(() => request.mockReset());
const button = (name: RegExp) => screen.getByRole('button', { name });
async function setup() {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(table);
  const mounted = render(<GripSession recording="a" />);
  const slider = await screen.findByRole('slider', { name: 'Cluster frame' });
  return { mounted, user, slider };
}
it('preserves the active frame when changing reference, withholds missing measurements', async () => {
  const { user, slider } = await setup();
  expect(request.mock.calls[0][0]).toBe('/api/tools/motion-capture/grip-relative');
  expect(request.mock.calls[0][1]?.body).toBe(
    JSON.stringify({ recording_name: 'a', reference: null }),
  );
  expect(slider).toHaveValue('1');
  await user.click(button(/Largest turn/i));
  expect(slider).toHaveValue('3');
  await user.click(button(/Largest offset/i));
  expect(slider).toHaveValue('1');
  fireEvent.change(slider, { target: { value: '2' } });
  expect(screen.getByRole('status')).toHaveTextContent(/unobserved/i);
  expect(button(/Use frame as reference/i)).toBeDisabled();
  fireEvent.change(slider, { target: { value: '3' } });
  request.mockResolvedValueOnce({
    ...table,
    reference: 3,
    samples: [
      { ...table.samples[3], time_s: 0.1 },
      table.samples[1],
      table.samples[2],
      { ...first, time_s: 0.13 },
    ],
  });
  await user.click(button(/Use frame as reference/i));
  await screen.findByText(/Reference · frame 4/i);
  expect(screen.getByRole('slider', { name: 'Cluster frame' })).toHaveValue('3');
  expect(request.mock.calls[1][1]?.body).toBe(
    JSON.stringify({ recording_name: 'a', reference: 3 }),
  );
});
it('does not mislabel a previously valid comparison after a failed pin', async () => {
  const { user } = await setup();
  request.mockRejectedValueOnce(new Error('sensitive file path'));
  await user.click(button(/Use frame as reference/i));
  expect(await screen.findByRole('alert')).toHaveTextContent(/could not change/i);
  expect(screen.queryByText(/sensitive/)).toBeNull();
  expect(screen.getByText(/Reference · frame 1/i)).toBeInTheDocument();
});
it('discards work on close', async () => {
  request.mockReturnValueOnce(new Promise(() => {}));
  const mounted = render(<GripSession recording="b" />);
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1));
  mounted.unmount();
  expect(request.mock.calls[0][1]?.signal?.aborted).toBe(true);
});
