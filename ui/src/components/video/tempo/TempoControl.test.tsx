import { createRef } from 'react';
import { beforeEach, afterEach, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { TempoControl } from './TempoControl';

const parent = createRef<HTMLVideoElement>();
const save = vi.fn();
const button = (name: string) => screen.getByRole('button', { name });
const click = (name: string) => fireEvent.click(button(name));

function workspace(source: string) {
  return <TempoControl source={source} player={parent} save={save} />;
}

function open() {
  const subject = render(workspace('blob:first'));
  click('Compare tempo');
  const video = screen.getByLabelText('Tempo clip') as HTMLVideoElement;
  Object.defineProperties(video, {
    duration: { configurable: true, value: 4 },
    readyState: { configurable: true, value: 3 },
  });
  fireEvent.loadedMetadata(video);
  fireEvent.loadedData(video);
  return { subject, video };
}

function mark(video: HTMLVideoElement, seconds: number, label: string) {
  video.currentTime = seconds;
  fireEvent.seeked(video);
  click('Mark ' + label);
}

function complete(video: HTMLVideoElement) {
  fireEvent.change(screen.getByLabelText('Club'), { target: { value: 'driver' } });
  fireEvent.change(screen.getByLabelText('Playback timing'), { target: { value: 'real-time' } });
  fireEvent.change(screen.getByLabelText('File fps'), { target: { value: '30' } });
  mark(video, 1, 'address');
  mark(video, 2, 'top');
  mark(video, 2.25, 'contact');
}

function upload(text: () => Promise<string>) {
  fireEvent.change(screen.getByLabelText('Load timing library'), {
    target: { files: [{ size: 300, text }] },
  });
}

const trial = {
  player: 'Club member',
  source: 'Lesson',
  address: 0,
  top: 24,
  contact: 32,
  step: 1,
  club: 'driver',
  mode: 'real-time',
};
const library = JSON.stringify({ schema: 'tempo-library/1', title: 'June', rows: [trial] });

beforeEach(() => {
  save.mockReset();
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
});
afterEach(() => {
  vi.restoreAllMocks();
});

// jsdom lacks native dialog methods. The ref lifecycle has its own suite.
vi.mock('@/utils/nativeDialogRef', () => ({
  nativeDialogRef: (node: HTMLDialogElement | null) => node?.setAttribute('open', ''),
}));

it('offers the study in Video Analyzer only after selecting a clip', async () => {
  const { VideoAnalyzerPage } = await import('@/pages/VideoAnalyzer');
  const original = URL.createObjectURL;
  URL.createObjectURL = () => 'blob:first';
  try {
    render(<VideoAnalyzerPage />);
    expect(screen.queryByRole('button', { name: 'Compare tempo' })).toBeNull();
    fireEvent.change(screen.getByTestId('video-file-input'), {
      target: { files: [new File(['fixture'], 'shot.mp4', { type: 'video/mp4' })] },
    });
    expect(await screen.findByRole('button', { name: 'Compare tempo' })).toBeInTheDocument();
  } finally {
    URL.createObjectURL = original;
  }
});

it('keeps the chosen marks for one source and clears them on replacement', () => {
  const { subject, video } = open();
  complete(video);
  expect(screen.getByTestId('tempo-value')).toHaveTextContent('4.00');
  click('Close tempo');
  click('Compare tempo');
  expect(screen.getByTestId('tempo-value')).toHaveTextContent('4.00');
  subject.rerender(workspace('blob:second'));
  expect(screen.queryByRole('dialog')).toBeNull();
  click('Compare tempo');
  expect(screen.queryByTestId('tempo-value')).toBeNull();
});

it('prevents recording through an active seek and requires an ordered clock', () => {
  const { video } = open();
  fireEvent.seeking(video);
  expect(button('Mark top')).toBeDisabled();
  fireEvent.seeked(video);
  complete(video);
  mark(video, 2.5, 'top');
  expect(screen.queryByTestId('tempo-value')).toBeNull();
  expect(screen.getByRole('alert')).toHaveTextContent(/order/i);
  expect(button('Export marks')).toBeDisabled();
});

it('filters references, avoids stale results and saves only the current observation', async () => {
  const { video } = open();
  complete(video);
  let finish!: (value: string) => void;
  upload(
    () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  );
  upload(async () => library);
  await screen.findByText('June');
  finish(library.replace('June', 'Earlier'));
  await waitFor(() => expect(screen.getByText('June')).toBeInTheDocument());
  expect(screen.queryByText('Earlier')).toBeNull();
  expect(screen.getByTestId('reference-tempo')).toHaveTextContent('3.00');
  click('Export marks');
  expect(save).toHaveBeenCalledOnce();
  const file = save.mock.calls[0][0] as Blob;
  const text = await new Promise<string>((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.readAsText(file);
  });
  expect(text).not.toContain('Club member');
  expect(text).not.toContain('blob:first');
  expect(JSON.parse(text).rows[0]).toMatchObject({
    address: 1,
    top: 2,
    contact: 2.25,
    step: 1 / 30,
  });
  fireEvent.change(screen.getByLabelText('Club'), { target: { value: 'iron' } });
  expect(screen.queryByTestId('reference-tempo')).toBeNull();
  expect(screen.getByText(/no matching/i)).toBeInTheDocument();
  upload(async () => '{');
  await screen.findByRole('alert');
  expect(screen.queryByText('June')).toBeNull();
});

it('shows a readable close-up of top timing with one count per player', async () => {
  const { video } = open();
  complete(video);
  upload(async () => library);
  const figure = await screen.findByRole('img', { name: /player counts/i });
  expect(figure).toHaveAccessibleName(/1 player from 67.5% to 87.5%/);
  expect(screen.getByText('67.5%')).toBeInTheDocument();
  expect(screen.getByText('87.5%')).toBeInTheDocument();
  expect(screen.getByText(/peak bin · 1 player/i)).toBeInTheDocument();
  mark(video, 2.24, 'top');
  expect(figure).toHaveAccessibleName(/to 100.0%/);
  mark(video, 1.01, 'top');
  expect(figure).toHaveAccessibleName(/from 0.0%/);
});

it('explains disabled steps and clears readings for uncertain playback', () => {
  const { video } = open();
  expect(button('+1 step')).toHaveAccessibleDescription(/file rate/i);
  complete(video);
  fireEvent.change(screen.getByLabelText('Playback timing'), { target: { value: '' } });
  expect(button('Export marks')).toHaveAccessibleDescription(/timing/i);
  expect(screen.queryByTestId('tempo-value')).toBeNull();
});
