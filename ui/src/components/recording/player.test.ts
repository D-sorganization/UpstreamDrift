import { it, expect, vi } from 'vitest';
import { RecordedPlayer, type Command } from './player';
import { FramePages } from './pages';

function batch(start: number, count: number) {
  return Array.from({ length: count }, (_, i) => ({
    frame_index: start + i,
    timestamp: (start + i) / 360,
    joints: [],
  }));
}
const acknowledge: (
  action: Command,
  index: number,
  signal: AbortSignal,
) => Promise<void> = async () => {};
function setup(
  hz = 360,
  frames = 720,
  control = acknowledge,
  read = async (start: number, count: number) => batch(start, count),
) {
  const render = vi.fn();
  let time = 0;
  const clock = () => time;
  const player = new RecordedPlayer(
    new FramePages(frames, read),
    frames,
    hz,
    control,
    render,
    clock,
  );
  const step = (ms: number) => {
    time += ms;
    player.tick();
  };
  return { player, render, step };
}
it.each([24, 60, 240, 359, 360])('advances by elapsed capture time at %i Hz', async (hz) => {
  const { player, step } = setup(hz);
  await player.open();
  await player.command('play');
  step(40);
  step(43);
  step(17);
  expect(player.view.frame?.frame_index).toBe(Math.floor(hz / 10));
  step(100);
  expect(player.view.frame?.frame_index).toBe(Math.floor(hz / 5));
});
it('holds a presented pose on pause and resumes from it rather than zero', async () => {
  const { player, step } = setup();
  await player.open();
  await player.command('play');
  step(250);
  expect(player.view.frame?.frame_index).toBe(90);
  await player.command('pause');
  step(500);
  expect(player.view.frame?.frame_index).toBe(90);
  await player.command('play');
  step(50);
  expect(player.view.frame?.frame_index).toBe(108);
  await player.command('seek', 100);
  step(100);
  expect(player.view.status).toBe('paused');
  expect(player.view.frame?.frame_index).toBe(100);
  await player.command('stop');
  expect(player.view.frame?.frame_index).toBe(0);
  expect(player.view.status).toBe('stopped');
});
it('changes speed without a phase jump, preserving the last pose before wrapping', async () => {
  const { player, step } = setup(240, 60);
  await player.open();
  await player.command('play');
  step(125);
  player.rate(0.25);
  step(250);
  expect(player.view.frame?.frame_index).toBe(45);
  step(249);
  expect(player.view.frame?.frame_index).toBe(59);
  step(1);
  expect(player.view.frame?.frame_index).toBe(0);
  expect(() => player.rate(0)).toThrow();
});
it('ignores late commands, including failed commands, after a newer seek', async () => {
  let fail!: (e: Error) => void;
  const control = vi
    .fn()
    .mockImplementationOnce(
      () =>
        new Promise((_, reject) => {
          fail = reject;
        }),
    )
    .mockResolvedValue(undefined);
  const { player } = setup(240, 700, control);
  await player.open();
  const old = player.command('seek', 14);
  await player.command('seek', 450);
  fail(new Error('old request'));
  await old;
  expect(player.view.frame?.frame_index).toBe(450);
  expect(player.view.error).toBe('');
  expect(control.mock.calls[0][2].aborted).toBe(true);
});
it('waits for the requested page and restarts elapsed timing when it arrives', async () => {
  let done!: (frames: ReturnType<typeof batch>) => void;
  const pending = new Promise<ReturnType<typeof batch>>((resolve) => {
    done = resolve;
  });
  const { player, step } = setup(360, 720, acknowledge, async (start, n) =>
    start === 120 ? pending : batch(start, n),
  );
  await player.open();
  await player.command('play');
  step(350);
  expect(player.view.waiting).toBe(true);
  expect(player.view.frame?.frame_index).toBe(0);
  step(500);
  done(batch(120, 120));
  await vi.waitFor(() => expect(player.view.waiting).toBe(false));
  expect(player.view.frame?.frame_index).toBe(126);
  step(50);
  expect(player.view.frame?.frame_index).toBe(144);
});
it('surfaces failures while preserving the last confirmed frame', async () => {
  const { player } = setup(24, 30, async () => {
    throw new Error('Denied');
  });
  await player.open();
  await player.command('seek', 12);
  expect(player.view.error).toBe('Denied');
  expect(player.view.status).not.toBe('playing');
  expect(player.view.frame?.frame_index).toBe(0);
});
it('drops stale updates when switching recordings', async () => {
  const { player, render } = setup();
  const task = player.open();
  player.dispose();
  render.mockClear();
  await task;
  expect(render).not.toHaveBeenCalled();
});
it('declines empty recordings and invalid rates before reading any frames', async () => {
  const read = vi.fn();
  for (const [hz, n] of [
    [0, 2],
    [240, 0],
    [-1, 1],
    [NaN, 240],
  ]) {
    const { player } = setup(hz, n, acknowledge, read);
    await player.open();
    expect(player.view.error).toMatch(/rate|empty/i);
  }
  expect(read).not.toHaveBeenCalled();
});
