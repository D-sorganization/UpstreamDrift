import { expect, it, vi } from 'vitest';
import { returnToPlayer } from './playerTime';

function setup() {
  const player = document.createElement('video');
  player.src = 'blob:lesson';
  Object.defineProperties(player, {
    duration: { value: 2.5, configurable: true },
    readyState: { value: 2, configurable: true },
    currentSrc: { value: 'blob:lesson', configurable: true },
  });
  player.pause = vi.fn();
  return player;
}

it.each([0, 1.234567, 2.5])('returns exact player time %s without rounding to a frame', (time) => {
  const player = setup();
  player.currentTime = 1;
  returnToPlayer(player, 'blob:lesson', time);
  expect(player.pause).toHaveBeenCalledOnce();
  expect(player.currentTime).toBe(time);
});

it.each([-1, 2.501, NaN, Infinity])('rejects an invalid preview time %s before pausing', (time) => {
  const player = setup();
  expect(() => returnToPlayer(player, 'blob:lesson', time)).toThrow();
  expect(player.pause).not.toHaveBeenCalled();
  expect(player.currentTime).toBe(0);
});

it.each([
  ['src', 'blob:other'],
  ['currentSrc', 'blob:stale'],
  ['readyState', 0],
  ['duration', NaN],
  ['duration', Infinity],
  ['duration', 0],
  ['error', { code: 3 }],
])('does not seek a stale or unusable player (%s)', (key, value) => {
  const player = setup();
  Object.defineProperty(player, key, { value });
  expect(() => returnToPlayer(player, 'blob:lesson', 1)).toThrow();
  expect(player.pause).not.toHaveBeenCalled();
});

it('reports missing previews, missing players and browser seek errors', () => {
  expect(() => returnToPlayer(null, 'blob:lesson', 1)).toThrow();
  const player = setup();
  expect(() => returnToPlayer(player, 'blob:lesson', null)).toThrow();
  Object.defineProperty(player, 'currentTime', {
    set: () => {
      throw new Error('decoder');
    },
  });
  expect(() => returnToPlayer(player, 'blob:lesson', 1)).toThrow(/seek/);
});
