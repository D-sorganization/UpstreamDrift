import { createRef } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { VideoGuides } from './VideoGuides';
import { installDialogStub } from './lengths/testDialog';

installDialogStub();

function mount() {
  const ref = createRef<HTMLVideoElement>();
  const node = (key: string) => (
    <VideoGuides key={key} videoRef={ref} image={{ width: 600, height: 1200 }}>
      {(drawing: boolean) => <video ref={ref} controls={!drawing} />}
    </VideoGuides>
  );
  const view = render(node('one'));
  const player = ref.current!;
  const pause = vi.spyOn(player, 'pause').mockImplementation(() => {});
  return { player, pause, replace: () => view.rerender(node('two')) };
}
function press(name: string) {
  fireEvent.click(screen.getByRole('button', { name }));
}
function surface() {
  return screen.getByRole('button', { name: /Place point/i });
}

it('pauses, rejects margin and duplicate clicks, then leaves playback controls free', () => {
  const { player, pause, replace } = mount();
  press('Angle');
  expect(pause).toHaveBeenCalled();
  expect(player.controls).toBe(false);
  const button = surface();
  vi.spyOn(button, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 600, 300));
  const click = (x: number, y: number) => fireEvent.click(button, { clientX: x, clientY: y, detail: 1 });
  click(30, 50);
  expect(screen.getByText(/inside the video/i)).toBeVisible();
  click(250, 100);
  click(300, 100);
  click(300, 100);
  expect(screen.getByText(/distinct/i)).toBeVisible();
  click(300, 200);
  expect(screen.getByText(/90.0°/)).toBeVisible();
  expect(player.controls).toBe(true);
  press('Hide Guides');
  expect(screen.queryByRole('img', { name: /Coaching guides/i })).toBeNull();
  press('Show Guides');
  expect(screen.getByRole('img', { name: /Coaching guides/i })).toBeVisible();
  replace();
  expect(screen.queryByText(/90.0°/)).toBeNull();
});

it('supports placement, cancellation and undo without a mouse', () => {
  mount();
  press('Line');
  const point = surface();
  expect(point).toHaveFocus();
  fireEvent.click(point);
  fireEvent.keyDown(point, { key: 'ArrowRight' });
  fireEvent.click(point);
  expect(screen.getByText(/0.0°/)).toBeVisible();
  press('Circle');
  fireEvent.click(surface());
  fireEvent.keyDown(surface(), { key: 'Escape' });
  expect(screen.queryByRole('button', { name: /Place point/i })).toBeNull();
  press('Circle');
  fireEvent.click(surface());
  fireEvent.keyDown(surface(), { key: 'ArrowDown' });
  fireEvent.click(surface());
  expect(screen.getByText(/radius/i)).toBeVisible();
  press('Undo');
  expect(screen.queryByText(/radius/i)).toBeNull();
  expect(screen.getByText(/0.0°/)).toBeVisible();
  press('Undo');
  expect(screen.queryByRole('img', { name: /Coaching guides/i })).toBeNull();
});

it('clears the length comparison and plane check on guide edits or clip replacement', () => {
  const { replace } = mount();
  for (const key of ['ArrowRight', 'ArrowDown']) {
    press('Line');
    fireEvent.click(surface());
    fireEvent.keyDown(surface(), { key });
    fireEvent.click(surface());
  }
  fireEvent.click(screen.getByText('Compare Lengths'));
  fireEvent.click(screen.getByRole('checkbox', { name: /same plane/i }));
  fireEvent.change(screen.getByLabelText('Known length'), { target: { value: '12' } });
  expect(screen.getByText('24 cm')).toBeVisible();
  press('Close');
  press('Hide Guides');
  expect(screen.queryByText('24 cm')).toBeNull();
  press('Show Guides');
  fireEvent.click(screen.getByText('Compare Lengths'));
  expect(screen.getByRole('checkbox', { name: /same plane/i })).not.toBeChecked();
  press('Close');
  press('Undo');
  expect(screen.queryByText('Compare Lengths')).toBeNull();
  replace();
  expect(screen.queryByText(/to horizontal/i)).toBeNull();
});
