import { createRef } from 'react';
import { beforeEach, afterEach, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { VideoAnalyzerPage } from '@/pages/VideoAnalyzer';
import { TempoControl } from './TempoControl';
import { useTempoStudy } from './useTempoStudy';

const parent = createRef<HTMLVideoElement>();
const save = vi.fn();
const button = (name: string) => screen.getByRole('button', { name });
const click = (name: string) => fireEvent.click(button(name));

/** Stands in for the page, whose controls drawer unmounts its contents when it closes. */
function Page({ source, drawer = true }: { source: string; drawer?: boolean }) {
  const study = useTempoStudy(source);
  return drawer ? (
    <aside>
      <TempoControl source={source} player={parent} study={study} save={save} />
    </aside>
  ) : null;
}

function workspace(source: string) {
  return <Page source={source} />;
}

function open() {
  const subject = render(workspace('blob:first'));
  return { subject, video: openTempoClip() };
}

function openTempoClip() {
  click('Compare tempo');
  const video = screen.getByLabelText('Tempo clip') as HTMLVideoElement;
  Object.defineProperties(video, {
    duration: { configurable: true, value: 4 },
    readyState: { configurable: true, value: 3 },
  });
  fireEvent.loadedMetadata(video);
  fireEvent.loadedData(video);
  return video;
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

it('offers tempo after clip selection and preserves the marks across a lesson review', async () => {
  const original = URL.createObjectURL;
  URL.createObjectURL = () => 'blob:first';
  try {
    render(<VideoAnalyzerPage />);
    expect(screen.queryByRole('button', { name: 'Compare tempo' })).toBeNull();
    fireEvent.change(screen.getByTestId('video-file-input'), {
      target: { files: [new File(['fixture'], 'shot.mp4', { type: 'video/mp4' })] },
    });
    await screen.findByRole('button', { name: 'Compare tempo' });
    complete(openTempoClip());
    click('Close tempo');
    click('Lesson cues');
    click('Close lesson');
    click('Compare tempo');
    expect(screen.getByTestId('tempo-value')).toHaveTextContent('4.00');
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

it('keeps the marks when the controls drawer closes and reopens', () => {
  const { subject, video } = open();
  complete(video);
  click('Close tempo');
  subject.rerender(<Page source="blob:first" drawer={false} />);
  subject.rerender(<Page source="blob:first" />);
  click('Compare tempo');
  expect(screen.getByRole('button', { name: 'Go to top' })).toHaveTextContent('2.0000 s');
  expect(screen.getByLabelText('Club')).toHaveValue('driver');
  subject.rerender(<Page source="blob:second" />);
  click('Compare tempo');
  expect(screen.getByRole('button', { name: 'Go to top' })).toHaveTextContent('Unmarked');
});

it('ignores a dismissed file picker and closes on its own cancel', () => {
  open();
  fireEvent(
    screen.getByLabelText('Load timing library'),
    new Event('cancel', { bubbles: true, cancelable: true }),
  );
  expect(screen.getByRole('dialog')).toBeInTheDocument();
  fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }));
  expect(screen.queryByRole('dialog')).toBeNull();
});

it('mounts outside the controls panel, which is hidden across the layout breakpoint', () => {
  open();
  expect(screen.getByRole('dialog').closest('aside')).toBeNull();
});

it('keeps the step buttons enabled during a seek so repeated key presses work', () => {
  const { video } = open();
  fireEvent.change(screen.getByLabelText('File fps'), { target: { value: '25' } });
  click('+1 step');
  Object.defineProperty(video, 'seeking', { configurable: true, value: true });
  fireEvent.seeking(video);
  expect(button('Mark top')).toBeDisabled();
  expect(button('+1 step')).toBeEnabled();
  click('+1 step');
  expect(video.currentTime).toBeCloseTo(0.08);
});
