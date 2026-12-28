import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { VideoAnalyzerPage } from './VideoAnalyzer';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it('uses one player for guide geometry and exposure readiness, clearing both on replacement', () => {
  let index = 0;
  vi.spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:local-' + ++index);
  const { container } = render(<VideoAnalyzerPage />);
  const choose = () =>
    fireEvent.change(container.querySelector('input[type="file"]')!, {
      target: { files: [new File(['x'], 'swing.mp4', { type: 'video/mp4' })] },
    });
  choose();
  const exposures = () => screen.getByRole('button', { name: 'Swing Exposures' });
  const video = container.querySelector('video')!;
  expect(exposures()).toBeDisabled();
  Object.defineProperties(video, {
    videoWidth: { value: 720 },
    videoHeight: { value: 1280 },
  });
  fireEvent.loadedMetadata(video);
  expect(screen.getByRole('button', { name: 'Line' })).toBeEnabled();
  expect(exposures()).toBeDisabled();
  Object.defineProperty(video, 'duration', { value: 2 });
  fireEvent.durationChange(video);
  expect(exposures()).toBeEnabled();
  expect(screen.getByRole('button', { name: 'Align Swing Stills' })).toBeEnabled();
  expect(parseFloat(screen.getByTestId('video-overlay-container').style.aspectRatio)).toBeCloseTo(
    720 / 1280,
  );
  choose();
  expect(exposures()).toBeDisabled();
  expect(screen.queryByRole('button', { name: 'Line' })).toBeNull();
  expect(container.querySelectorAll('video')).toHaveLength(1);
});
