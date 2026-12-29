import { render, screen, fireEvent } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { VideoAnalyzerPage } from '@/pages/VideoAnalyzer';

it('links a local recording before server analysis and resets the alignment with the movie', async () => {
  const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  const dialog = HTMLDialogElement.prototype;
  const { showModal, close } = dialog;
  const { createObjectURL, revokeObjectURL } = URL;
  dialog.showModal = function () {
    this.open = true;
  };
  dialog.close = function () {
    this.open = false;
    this.dispatchEvent(new Event('close'));
  };
  URL.createObjectURL = vi.fn().mockReturnValueOnce('blob:one').mockReturnValue('blob:two');
  URL.revokeObjectURL = vi.fn();
  try {
    const { container } = render(<VideoAnalyzerPage />);
    const button = (name: string) => screen.getByRole('button', { name });
    const choose = () =>
      fireEvent.change(screen.getByTestId('video-file-input'), {
        target: { files: [new File(['data'], 'swing.mp4', { type: 'video/mp4' })] },
      });
    choose();
    const video = container.querySelector('video')!;
    video.currentTime = 0.2;
    expect(button('Link measurements').closest('aside')).toBeNull();
    fireEvent.click(button('Link measurements'));
    const preview = screen.getByLabelText('Signal preview') as HTMLVideoElement;
    Object.defineProperty(preview, 'duration', { value: 1 });
    fireEvent.loadedMetadata(preview);
    expect(preview.currentTime).toBe(0.2);
    fireEvent.change(screen.getByLabelText('Video position'), { target: { value: '.65' } });
    fireEvent.click(button('Use position'));
    expect(video.currentTime).toBe(0.65);
    expect(screen.queryByRole('dialog', { name: 'Linked measurements' })).toBeNull();
    fireEvent.click(button('Link measurements'));
    expect(screen.getByLabelText('Signal preview')).toBe(preview);
    fireEvent.click(button('Close measurements'));
    choose();
    fireEvent.click(button('Link measurements'));
    expect(screen.getByLabelText('Signal preview')).not.toBe(preview);
  } finally {
    Object.assign(URL, { createObjectURL, revokeObjectURL });
    Object.assign(dialog, { showModal, close });
    pause.mockRestore();
  }
});
