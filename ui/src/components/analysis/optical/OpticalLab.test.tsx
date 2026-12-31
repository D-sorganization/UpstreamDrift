import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpticalLab } from './OpticalLab';
import { fileText } from './optical.fixture';

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

const file = (side: string, read: () => Promise<string>) => {
  const local = new File([], side + '.trc');
  Object.defineProperty(local, 'text', { value: read });
  fireEvent.change(screen.getByLabelText(side + ' TRC'), { target: { files: [local] } });
};

async function loadPair() {
  render(<OpticalLab />);
  file('Reference', async () => fileText());
  file('Player', async () => fileText().replace('0.41', '0.405'));
  await screen.findByRole('img', { name: /Overlay/ });
}

describe('local optical replay', () => {
  it('links markers at manual zero, preserves scale, allows projection changes, and discloses interpolation', async () => {
    const fetch = vi.spyOn(globalThis, 'fetch');
    await loadPair();
    expect(screen.getByText('0 mm', { selector: 'strong' })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Player zero frame'), { target: { value: '8' } });
    expect(screen.getByText('2000 mm', { selector: 'strong' })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Relative time'), { target: { value: '0.002' } });
    expect(screen.getAllByText(/Interpolated/)).toHaveLength(2);
    fireEvent.click(screen.getByLabelText('Smooth playback'));
    expect(screen.queryByText(/Interpolated/)).toBeNull();
    fireEvent.change(screen.getByLabelText('View layout'), { target: { value: 'paired' } });
    expect(screen.getAllByRole('img')).toHaveLength(2);
    fireEvent.change(screen.getByLabelText('Viewing angle'), { target: { value: '90' } });
    fireEvent.click(screen.getByRole('button', { name: 'Return to zero' }));
    expect(screen.getByLabelText('Relative time')).toHaveValue('0');
    expect(fetch).not.toHaveBeenCalled();
  });
  it('can hide setup to recover space on a phone without resetting the cursor', async () => {
    await loadPair();
    fireEvent.change(screen.getByLabelText('Relative time'), { target: { value: '0.002' } });
    fireEvent.click(screen.getByRole('button', { name: 'Hide alignment' }));
    expect(screen.getByLabelText('Reference TRC')).not.toBeVisible();
    expect(screen.getByLabelText('Relative time')).toHaveValue('0.002');
    fireEvent.click(screen.getByRole('button', { name: 'Show alignment' }));
    expect(screen.getByLabelText('Reference TRC')).toBeVisible();
  });
  it('cancels an older pending read and clears the view on failed replacement', async () => {
    await loadPair();
    let release!: (value: string) => void;
    const pending = new Promise<string>((resolve) => {
      release = resolve;
    });
    file('Reference', () => pending);
    expect(screen.queryByRole('img')).toBeNull();
    file('Reference', async () => 'garbage');
    await screen.findByText(/OpenSim TRC v4 file/);
    await act(async () => release(fileText()));
    expect(screen.queryByRole('img')).toBeNull();
  });
  it('lets the coach retry a corrected TRC at the same path after a parse error', async () => {
    const user = userEvent.setup();
    render(<OpticalLab />);
    const picker = screen.getByLabelText<HTMLInputElement>('Reference TRC');
    const recording = new File([], 'reference.trc');
    const text = vi.fn().mockResolvedValueOnce('garbage').mockResolvedValue(fileText());
    Object.defineProperty(recording, 'text', { value: text });

    await user.upload(picker, recording);
    expect(await screen.findByRole('alert')).toHaveTextContent(/OpenSim TRC v4 file/);
    await user.upload(picker, recording);
    expect(text).toHaveBeenCalledTimes(2);
    expect(await screen.findByLabelText('Reference zero frame')).toBeInTheDocument();
    expect(screen.queryByRole('alert')).toBeNull();
    await user.click(picker);
    expect(picker.files?.[0]).toBe(recording);
  });

  it('can recover an unavailable stance frame without replacing the recording', async () => {
    render(<OpticalLab />);
    file('Reference', async () => fileText().replace('-0.25', 'NaN'));
    file('Player', async () => fileText());
    await screen.findByRole('img', { name: /Overlay/ });
    expect(screen.getByLabelText('Reference stance frame')).toHaveValue(8);
    fireEvent.change(screen.getByLabelText('Reference stance frame'), { target: { value: '7' } });
    await screen.findByText(/Missing ankle marker/);
    fireEvent.change(screen.getByLabelText('Reference stance frame'), { target: { value: '8' } });
    expect(await screen.findByRole('img', { name: /Overlay/ })).toBeInTheDocument();
  });
  it('stops at the common end and resets on a different anchor', async () => {
    await loadPair();
    const play = () => fireEvent.click(screen.getByRole('button', { name: 'Play comparison' }));
    vi.useFakeTimers();
    play();
    act(() => vi.advanceTimersByTime(130));
    expect(Number((screen.getByLabelText('Relative time') as HTMLInputElement).value)).toBeCloseTo(0.02);
    play();
    fireEvent.change(screen.getByLabelText('Reference zero frame'), { target: { value: '8' } });
    expect(screen.getByLabelText('Relative time')).toHaveValue('0');
    expect(screen.getByRole('button', { name: 'Play comparison' })).toBeInTheDocument();
    vi.useRealTimers();
    file('Player', async () => fileText());
    await waitFor(() => expect(screen.getByRole('img')).toBeInTheDocument());
  });
});
