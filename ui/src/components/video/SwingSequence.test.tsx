import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { SwingSequence } from './SwingSequence';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function setup() {
  const player = document.createElement('video');
  Object.defineProperties(player, {
    videoWidth: { value: 100 },
    videoHeight: { value: 200 },
    readyState: { value: 4 },
    pause: { value: vi.fn() },
  });
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    drawImage: vi.fn(),
  } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockReturnValue('data:image/jpeg;base64,YWJj');
  const save = vi.fn();
  const modal = () => fireEvent.click(screen.getByRole('button', { name: /Edit sheet/ }));
  const element = (key: string) => (
    <SwingSequence key={key} player={{ current: player }} download={save} />
  );
  const view = render(element('first'));
  function installDialogMethods() {
    const dialog = view.container.querySelector('dialog')!;
    dialog.showModal = () => dialog.setAttribute('open', '');
    dialog.close = () => dialog.removeAttribute('open');
  }
  installDialogMethods();
  const button = (name: string) => screen.getByRole('button', { name });
  const capture = (seconds: number) => {
    player.currentTime = seconds;
    fireEvent.click(button('Save paused still'));
  };
  return {
    player,
    save,
    capture,
    button,
    modal,
    replace: () => {
      view.rerender(element('replacement'));
      installDialogMethods();
    },
  };
}

describe('coach sequence editor', () => {
  it('reorders without losing annotations, pauses to jump and exports the remaining selection', async () => {
    const { player, save, capture, button, modal } = setup();
    modal();
    expect(button('Download sheet')).toBeDisabled();
    fireEvent.click(button('Close'));
    capture(3.015);
    modal();
    fireEvent.change(screen.getByLabelText('Sheet title'), { target: { value: 'Thursday practice' } });
    fireEvent.change(screen.getByLabelText('Position at 3.015 s'), { target: { value: 'Finish' } });
    fireEvent.change(screen.getByLabelText('Cue at 3.015 s'), {
      target: { value: 'Hold for two breaths' },
    });
    fireEvent.click(button('Close'));
    capture(1.02);
    modal();
    expect(screen.getAllByRole('img').map((img) => img.getAttribute('alt'))).toEqual([
      'Still at 1.020 s',
      'Still at 3.015 s',
    ]);
    fireEvent.click(button('Go to 3.015 s'));
    expect(player.pause).toHaveBeenCalledOnce();
    expect(player.currentTime).toBe(3.015);
    modal();
    fireEvent.click(button('Remove 1.020 s'));
    fireEvent.click(button('Download sheet'));
    const [file, name] = save.mock.calls[0];
    expect(name).toBe('swing-sequence.html');
    expect(file.type).toContain('text/html');
    const reader = new FileReader();
    const result = new Promise((resolve) => {
      reader.onload = () => resolve(reader.result);
    });
    reader.readAsText(file);
    const content = await result;
    for (const label of ['Thursday practice', 'Finish', 'Hold for two breaths'])
      expect(content).toContain(label);
    expect(content).not.toContain('1.020 s');
  });
  it('shows recoverable errors and clears both notes and images on source replacement', () => {
    const { capture, replace, button, modal } = setup();
    capture(2);
    capture(2);
    expect(screen.getByRole('alert')).toHaveTextContent(/already/i);
    capture(3);
    expect(screen.queryByRole('alert')).toBeNull();
    modal();
    fireEvent.change(screen.getByLabelText('Sheet title'), { target: { value: 'Private' } });
    replace();
    modal();
    expect(screen.queryByDisplayValue('Private')).toBeNull();
    expect(screen.queryByRole('img')).toBeNull();
    expect(button('Download sheet')).toBeDisabled();
  });

  it('pauses playback on entering the editor and keeps the current position', () => {
    const { player, modal } = setup();
    player.currentTime = 1.5;
    Object.defineProperty(player, 'paused', { value: false });
    modal();
    expect(player.pause).toHaveBeenCalledOnce();
    expect(player.currentTime).toBe(1.5);
  });

  it('restores the last removed image, position and cue in time order', () => {
    const { capture, modal, button } = setup();
    capture(2);
    capture(1);
    modal();
    fireEvent.change(screen.getByLabelText('Position at 1.000 s'), { target: { value: 'Setup' } });
    fireEvent.change(screen.getByLabelText('Cue at 1.000 s'), { target: { value: 'Relax grip' } });
    fireEvent.click(button('Remove 1.000 s'));
    fireEvent.click(button('Undo removal'));
    expect(screen.getByLabelText('Position at 1.000 s')).toHaveValue('Setup');
    expect(screen.getByLabelText('Cue at 1.000 s')).toHaveValue('Relax grip');
    expect(screen.getAllByRole('img')[0]).toHaveAttribute('alt', 'Still at 1.000 s');
    expect(screen.queryByRole('button', { name: 'Undo removal' })).toBeNull();
  });

  it('clears undo on new capture or clip replacement', () => {
    const { capture, modal, button, replace } = setup();
    capture(1);
    modal();
    fireEvent.click(button('Remove 1.000 s'));
    fireEvent.click(button('Close'));
    capture(1);
    modal();
    expect(screen.queryByRole('button', { name: 'Undo removal' })).toBeNull();
    fireEvent.click(button('Remove 1.000 s'));
    replace();
    modal();
    expect(screen.queryByRole('button', { name: 'Undo removal' })).toBeNull();
  });
});
