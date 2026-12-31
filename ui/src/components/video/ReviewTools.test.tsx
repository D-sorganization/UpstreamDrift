import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { useLesson } from './cues/useLesson';
import { ReviewTools } from './ReviewTools';

it('groups local video actions around the main clock and drops old readings during replacement', () => {
  const video = document.createElement('video');
  video.pause = vi.fn();
  const file = new File([], 'test.webm');
  const player = { current: video };
  const open = vi.fn();
  function Tools({ source }: { source: string }) {
    const notebook = useLesson(file);
    return <ReviewTools {...{ source, file, player, notebook, open }} />;
  }
  const view = render(<Tools source="blob:first" />);
  expect(screen.getByRole('region', { name: 'Local review' })).toBeVisible();
  expect(screen.queryByText('0.000 s')).toBeNull();
  Object.defineProperties(video, {
    currentSrc: { value: 'blob:first' },
    readyState: { value: 2 },
  });
  video.currentTime = 0.3876;
  fireEvent.seeked(video);
  expect(screen.getByText('0.388 s')).toBeVisible();
  for (const [name, target] of [
    ['Compare Videos', 'pair'],
    ['Trace motion', 'trace'],
    ['Compare positions', 'positions'],
  ]) {
    fireEvent.click(screen.getByRole('button', { name }));
    expect(open).toHaveBeenLastCalledWith(target);
  }
  expect(screen.getByRole('button', { name: 'Lesson cues' })).toBeVisible();
  expect(screen.getByRole('button', { name: 'Detail Lens' })).toBeVisible();
  view.rerender(<Tools source="blob:new" />);
  fireEvent.timeUpdate(video);
  expect(screen.queryByText('0.388 s')).toBeNull();
});
