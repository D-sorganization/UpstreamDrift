import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, afterEach, expect, it, vi } from 'vitest';
import { LessonStudio } from './LessonStudio';
import { encode, identify } from './lesson';

vi.mock('./lesson', async (original) => ({
  ...(await original<typeof import('./lesson')>()),
  identify: vi.fn(),
}));
const id = 'e'.repeat(64);
const file = new File(['test'], 'local.mp4');
const first = { title: 'Impact', start: 0.8, end: null, observation: '', practice: '' };
const payload = encode([first], { duration: 1, size: 4, id });
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const edit = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } });
const upload = (body: string) =>
  fireEvent.change(screen.getByLabelText('Load lesson'), {
    target: { files: [new File([body], 'cues.json')] },
  });
beforeEach(() => {
  vi.mocked(identify).mockResolvedValue(id);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: {
      configurable: true,
      value: function (this: HTMLDialogElement) {
        this.open = true;
      },
    },
    close: {
      configurable: true,
      value: function (this: HTMLDialogElement) {
        this.open = false;
      },
    },
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  Reflect.deleteProperty(HTMLDialogElement.prototype, 'showModal');
  Reflect.deleteProperty(HTMLDialogElement.prototype, 'close');
});
function studio() {
  const main = document.createElement('video');
  main.currentTime = 0.2;
  const props = {
    source: 'blob:test',
    file,
    open: true,
    player: { current: main },
    close: vi.fn(),
    onApply: (t: number) => {
      main.currentTime = t;
    },
    download: vi.fn(),
  };
  const view = render(<LessonStudio {...props} />);
  function metadata() {
    const el = screen.getByLabelText('Lesson preview') as HTMLVideoElement;
    Object.defineProperty(el, 'duration', { configurable: true, value: 1 });
    fireEvent.loadedMetadata(el);
    return el;
  }
  const preview = metadata();
  return { props, main, preview, view, metadata };
}
it('keeps the lesson between visits and explicitly applies a timestamp to the player', async () => {
  const { props, main, view, metadata } = studio();
  click('Add cue');
  edit('Cue title', 'Turn');
  edit('Practice cue', 'Slow rehearsal');
  edit('Lesson time in seconds', '0.68');
  click('End here');
  expect(screen.getByLabelText('Loop cue')).toBeEnabled();
  expect(main.currentTime).toBe(0.2);
  edit('Lesson time in seconds', '0.7');
  click('Start here');
  expect(screen.getByRole('alert')).toHaveTextContent(/end/);
  click('Close lesson');
  expect(props.close).toHaveBeenCalled();
  view.rerender(<LessonStudio {...props} open={false} />);
  view.rerender(<LessonStudio {...props} />);
  metadata();
  expect(screen.getByLabelText('Cue title')).toHaveValue('Turn');
  edit('Lesson time in seconds', '0.45');
  click('Use this position');
  expect(main.currentTime).toBe(0.45);
  await waitFor(() => expect(props.close).toHaveBeenCalledTimes(2));
});
it('keeps the current cues until a matching import is accepted, supports undo and exports both formats', async () => {
  const { props } = studio();
  click('Add cue');
  edit('Cue title', 'Start');
  await waitFor(() => expect(screen.getByLabelText('Load lesson')).toBeEnabled());
  upload(payload.replace(id, 'b'.repeat(64)));
  expect(await screen.findByRole('alert')).toHaveTextContent('different recording');
  expect(screen.getByLabelText('Cue title')).toHaveValue('Start');
  upload(payload);
  await screen.findByRole('button', { name: 'Replace lesson' });
  click('Replace lesson');
  expect(screen.getByLabelText('Cue title')).toHaveValue('Impact');
  click('Add cue');
  edit('Cue title', 'Before');
  click('Move earlier');
  click('Remove cue');
  expect(screen.getByLabelText('Cue title')).toHaveValue('Impact');
  click('Undo removal');
  expect(screen.getByLabelText('Cue title')).toHaveValue('Before');
  click('Save lesson');
  click('Save handout');
  expect(props.download.mock.calls.map((call) => call[1])).toEqual([
    'swing-lesson.json',
    'swing-lesson.txt',
  ]);
});
it('still allows a text handout if browser file matching is unavailable', async () => {
  vi.mocked(identify).mockRejectedValueOnce(new Error('Unavailable'));
  studio();
  click('Add cue');
  expect(await screen.findByText(/Cannot match/)).toBeVisible();
  expect(screen.getByRole('button', { name: 'Save handout' })).toBeEnabled();
  expect(screen.getByRole('button', { name: 'Save lesson' })).toBeDisabled();
});

it('opens before analysis and leaves a different selected clip free of cues', async () => {
  const { VideoAnalyzerPage } = await import('../../../pages/VideoAnalyzer');
  const original = URL.createObjectURL;
  let count = 0;
  URL.createObjectURL = () => 'blob:video' + ++count;
  try {
    const view = render(<VideoAnalyzerPage />);
    const choose = () =>
      fireEvent.change(view.container.querySelector('[data-testid="video-file-input"]')!, {
        target: { files: [new File(['clip' + count], 'capture.mp4', { type: 'video/mp4' })] },
      });
    expect(screen.queryByText('Lesson cues')).toBeNull();
    choose();
    fireEvent.click(await screen.findByRole('button', { name: 'Lesson cues' }));
    const preview = screen.getByLabelText('Lesson preview');
    Object.defineProperty(preview, 'duration', { value: 5 });
    fireEvent.loadedMetadata(preview);
    click('Add cue');
    edit('Cue title', 'Save my cue');
    click('Close lesson');
    click('Lesson cues');
    expect(screen.getByLabelText('Cue title')).toHaveValue('Save my cue');
    click('Close lesson');
    choose();
    click('Lesson cues');
    expect(screen.queryByLabelText('Cue title')).toBeNull();
  } finally {
    URL.createObjectURL = original;
  }
});

it('marks the selected interval on the full video clock while editing', async () => {
  studio();
  click('Add cue');
  edit('Lesson time in seconds', '0.6');
  click('End here');
  const strip = screen.getByRole('img', { name: 'Cue positions on video clock' });
  const selected = strip.querySelector<HTMLElement>('[data-active="true"]');
  expect(selected?.style.left).toBe('20%');
  expect(parseFloat(selected!.style.width)).toBeCloseTo(40);
  click('Add cue');
  expect(strip.children).toHaveLength(2);
  await waitFor(() => expect(screen.getByLabelText('Load lesson')).toBeEnabled());
});

it('stays open when the lesson file picker is dismissed and closes on its own cancel', async () => {
  const { props } = studio();
  await waitFor(() => expect(screen.getByLabelText('Load lesson')).toBeEnabled());
  fireEvent(screen.getByLabelText('Load lesson'), new Event('cancel', { bubbles: true }));
  expect(props.close).not.toHaveBeenCalled();
  fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }));
  expect(props.close).toHaveBeenCalledTimes(1);
});

it('mounts outside the controls panel, which is hidden across the layout breakpoint', async () => {
  const { LessonControl } = await import('./LessonControl');
  render(
    <aside>
      <LessonControl
        source="blob:test"
        file={file}
        player={{ current: null }}
        onApply={vi.fn()}
        notebook={{ lesson: { cues: [], index: 0 }, update: vi.fn() }}
      />
    </aside>,
  );
  click('Lesson cues');
  expect(screen.getByRole('dialog').closest('aside')).toBeNull();
  await waitFor(() => expect(screen.getByLabelText('Load lesson')).toBeInTheDocument());
});

it('keeps the current lesson open if its player was replaced', () => {
  const { props, view } = studio();
  props.onApply = () => { throw new Error('Recording changed'); };
  view.rerender(<LessonStudio {...props} />);
  click('Add cue');
  click('Use this position');
  expect(screen.getByRole('alert')).toHaveTextContent('Recording changed');
  expect(props.close).not.toHaveBeenCalled();
  expect(screen.getByLabelText('Cue title')).toBeVisible();
});
