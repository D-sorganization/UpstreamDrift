import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { VideoAnalyzerPage } from './VideoAnalyzer';

it('keeps the analysis player and releases all local URLs when leaving review', () => {
  const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  const network = vi.spyOn(globalThis, 'fetch');
  const create = vi.fn((file: File) => 'blob:' + file.name);
  const revoke = vi.fn();
  const original = [URL.createObjectURL, URL.revokeObjectURL] as const;
  URL.createObjectURL = create;
  URL.revokeObjectURL = revoke;
  const proto = HTMLDialogElement.prototype;
  const { showModal, close } = proto;
  proto.showModal = function () {
    this.open = true;
  };
  proto.close = function () {
    this.open = false;
  };
  try {
    const view = render(<VideoAnalyzerPage />);
    function choose(el: HTMLElement, name: string) {
      fireEvent.change(el, { target: { files: [new File(['a'], name, { type: 'video/mp4' })] } });
    }
    choose(screen.getByTestId('video-file-input'), 'player.mp4');
    const primary = screen.getByTestId('video-player');
    fireEvent.click(screen.getByRole('button', { name: 'Compare Videos' }));
    expect(pause).toHaveBeenCalled();
    expect(screen.getByRole('dialog')).toBeVisible();
    choose(screen.getByLabelText('Reference Clip'), 'other.mp4');
    expect(screen.getByLabelText('Reference Video')).toHaveAttribute('src', 'blob:other.mp4');
    // Dismissing the file picker fires a bubbling cancel from the input, not from the dialog.
    fireEvent(screen.getByLabelText('Reference Clip'), new Event('cancel', { bubbles: true }));
    expect(screen.getByLabelText('Reference Video')).toHaveAttribute('src', 'blob:other.mp4');
    choose(screen.getByLabelText('Reference Clip'), 'again.mp4');
    expect(revoke).toHaveBeenCalledWith('blob:other.mp4');
    fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.getByTestId('video-player')).toBe(primary);
    expect(revoke).toHaveBeenCalledWith('blob:again.mp4');
    expect(revoke).not.toHaveBeenCalledWith('blob:player.mp4');
    view.unmount();
    expect(revoke).toHaveBeenCalledWith('blob:player.mp4');
    expect(network).not.toHaveBeenCalled();
  } finally {
    [URL.createObjectURL, URL.revokeObjectURL] = original;
    proto.showModal = showModal;
    proto.close = close;
    vi.restoreAllMocks();
  }
});
