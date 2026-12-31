import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { CandidateReview } from './CandidateReview';
import { fetchCandidatePreviewFrame, type CandidatePreviewFrame } from '@/api/matchedSwings';

vi.mock('@/components/visualization/MocapSkeleton3D', () => ({
  default: () => <div>Existing 3D Scene</div>,
}));
vi.mock('@/api/matchedSwings', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/api/matchedSwings')>()),
  fetchCandidatePreviewFrame: vi.fn(),
}));
const get = vi.mocked(fetchCandidatePreviewFrame);
afterEach(() => get.mockReset());
function example(id = 'one', index = 0): CandidatePreviewFrame {
  return {
    id,
    frame_index: index,
    frame_count: 5,
    joints: ['Lead', 'Trail', 'Ball'].map((name, i) => ({
      name,
      position: [
        [0.003, 0.004, 0],
        [0, 0, 0.012],
        [1, 0, 0],
      ][i],
      parent: null,
      confidence: 1,
    })),
    target_markers: ['Ball', 'Trail', 'Lead'].map((name) => ({
      name,
      position: [0, 0, 0],
      valid: name !== 'Ball',
    })),
  };
}
it('keeps the original model while explaining target coverage and signed offsets', async () => {
  get.mockResolvedValue(example());
  render(<CandidateReview runId="one" />);
  expect(await screen.findByText('Existing 3D Scene')).toBeVisible();
  expect(screen.getByText('2 / 3 Paired')).toBeVisible();
  expect(screen.getByText('9.19 mm')).toBeVisible();
  expect(screen.getByLabelText('Focus Marker')).toHaveValue('Trail');
  expect(screen.getByRole('img', { name: /Target and model/ })).toBeVisible();
  fireEvent.change(screen.getByLabelText('Projection'), { target: { value: 'XY' } });
  fireEvent.change(screen.getByLabelText('Focus Marker'), { target: { value: 'Lead' } });
  expect(screen.getByText('+3.00 mm')).toBeVisible();
  expect(screen.getByText('+4.00 mm')).toBeVisible();
  expect(screen.getByLabelText('Projection')).toHaveValue('XY');
});

it('withholds RMS for masked targets and still renders legacy model-only frames', async () => {
  const payload = example();
  get.mockResolvedValueOnce({
    ...payload,
    target_markers: payload.target_markers?.map((t) => ({ ...t, valid: false })),
  });
  const { rerender } = render(<CandidateReview runId="one" />);
  expect(await screen.findByText(/No valid marker pairs/)).toBeVisible();
  expect(screen.queryByText('0.00 mm')).toBeNull();
  get.mockResolvedValueOnce({ ...example('two'), target_markers: undefined });
  rerender(<CandidateReview runId="two" />);
  expect(await screen.findByText('Existing 3D Scene')).toBeVisible();
  expect(screen.queryByLabelText('Focus Marker')).toBeNull();
  expect(screen.queryByText(/No valid marker pairs/)).toBeNull();
});

it('keeps the most recently requested frame when older requests arrive late', async () => {
  let finish!: (frame: CandidatePreviewFrame) => void;
  get
    .mockResolvedValueOnce(example())
    .mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    )
    .mockResolvedValueOnce(example('one', 4));
  render(<CandidateReview runId="one" />);
  const slider = await screen.findByLabelText('Preview frame');
  fireEvent.change(slider, { target: { value: '2' } });
  await waitFor(() => expect(get).toHaveBeenCalledWith('one', 2));
  fireEvent.change(slider, { target: { value: '4' } });
  expect(await screen.findByText('Frame 5 / 5')).toBeVisible();
  await act(async () => finish(example('one', 2)));
  expect(slider).toHaveValue('4');
  expect(screen.getByText('Frame 5 / 5')).toBeVisible();
});

it('checks the returned run identity and supports recovery', async () => {
  get.mockResolvedValueOnce(example('old')).mockResolvedValueOnce(example('new'));
  render(<CandidateReview runId="new" />);
  expect(await screen.findByRole('alert')).toHaveTextContent('Frame unavailable');
  expect(screen.queryByText('Existing 3D Scene')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  expect(await screen.findByText('Existing 3D Scene')).toBeVisible();
});

it('keeps a pinned marker unavailable instead of silently selecting a different one', async () => {
  const next = example('one', 1);
  get
    .mockResolvedValueOnce(example())
    .mockResolvedValueOnce({
      ...next,
      target_markers: next.target_markers?.filter((t) => t.name !== 'Lead'),
    });
  render(<CandidateReview runId="one" />);
  fireEvent.change(await screen.findByLabelText('Focus Marker'), { target: { value: 'Lead' } });
  fireEvent.change(screen.getByLabelText('Preview frame'), { target: { value: '1' } });
  expect(await screen.findByText(/Selected marker unavailable/)).toBeVisible();
  expect(screen.getByLabelText('Focus Marker')).toHaveValue('Lead');
  fireEvent.click(screen.getByLabelText('Follow Largest'));
  expect(screen.getByLabelText('Focus Marker')).toHaveValue('Trail');
});

it('keeps invalid model coordinates away from the graphics engine', async () => {
  const frame = example();
  frame.joints[0].position = [0, NaN, 1];
  get.mockResolvedValue(frame);
  render(<CandidateReview runId="one" />);
  expect(await screen.findByRole('alert')).toHaveTextContent('Frame unavailable');
  expect(screen.queryByText('Existing 3D Scene')).toBeNull();
});

it('previews a frame with a lost target and leaves that marker out of the fit', async () => {
  const frame = example();
  frame.target_markers = frame.target_markers?.map((t) =>
    t.name === 'Ball' ? { ...t, position: [null, null, null], valid: false } : t,
  );
  get.mockResolvedValue(frame);
  render(<CandidateReview runId="one" />);
  expect(await screen.findByText('Existing 3D Scene')).toBeVisible();
  expect(screen.queryByRole('alert')).toBeNull();
  expect(screen.getByText('2 / 3 Paired')).toBeVisible();
  expect(screen.getByText('9.19 mm')).toBeVisible();
});
