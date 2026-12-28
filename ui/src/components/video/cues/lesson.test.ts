import { webcrypto } from 'node:crypto';
import { Blob as NodeBlob } from 'node:buffer';
import { expect, it } from 'vitest';
import { encode, decode, identify, handout, move, mark, type Cue } from './lesson';
const cue: Cue = {
  title: 'Top',
  observation: 'Lead foot stays down',
  practice: 'Pause here',
  start: 0.52,
  end: 0.86,
};
const intro = { ...cue, start: 0, end: null, title: 'Address' };
const clip = { id: 'd'.repeat(64), size: 25232, duration: 2.05 };
const lesson = [cue, intro];

it('round trips a lesson in teaching order with the original timing', () => {
  const file = encode(lesson, clip);
  expect(decode(file, clip)).toEqual(lesson);
  expect(JSON.parse(file).version).toBe(1);
  expect(decode(file, { ...clip, duration: 2.05001 })).toEqual(lesson);
});
it('declines video replacements and invalid versions or timestamp types', () => {
  const file = encode(lesson, clip);
  for (const mismatch of [{ id: '1'.repeat(64) }, { size: 583 }, { duration: 2.5 }]) {
    expect(() => decode(file, { ...clip, ...mismatch })).toThrow(/recording/i);
  }
  for (const bad of ['{}', 'null', file.replace('"version":1', '"version":3'), 'bad']) {
    expect(() => decode(bad, clip)).toThrow();
  }
});
it('limits imports and rejects invalid cue content', () => {
  const payload = JSON.parse(encode(lesson, clip));
  for (const change of [
    { start: -1 },
    { start: 0.86 },
    { end: 0.85, start: 0.85 },
    { end: 2.8 },
    { start: '0.82' },
    { practice: 12 },
    { title: 'a'.repeat(81) },
    { observation: 'x'.repeat(801) },
  ]) {
    const invalid = JSON.stringify({ ...payload, cues: [{ ...cue, ...change }] });
    expect(() => decode(invalid, clip)).toThrow();
  }
  expect(() => encode(Array(41).fill(cue), clip)).toThrow();
  expect(() => encode([], clip)).toThrow();
  expect(() => decode(' '.repeat(800000) + JSON.stringify(payload), clip)).toThrow();
});
it('reorders without changing the original array or underlying observations', () => {
  expect(move(lesson, 0, 1)).toEqual([intro, cue]);
  expect(lesson).toEqual([cue, intro]);
  expect(() => move(lesson, 0, -1)).toThrow(RangeError);
  expect(() => move(lesson, 1, 2)).toThrow(RangeError);
});
it('rejects reversed markers and allows a single still', () => {
  expect(mark(cue, 'still', 1, 2)).toEqual({ ...cue, start: 1, end: null });
  expect(mark(cue, 'end', 1, 2)).toEqual({ ...cue, end: 1 });
  expect(mark(cue, 'start', 0.2, 2)).toEqual({ ...cue, start: 0.2 });
  expect(() => mark(cue, 'start', 0.9, 2)).toThrow(/end/i);
  expect(() => mark(cue, 'end', 0.2, 2)).toThrow(/start/i);
  expect(() => mark(cue, 'end', 3, 2)).toThrow();
});
it('exports a legible text copy without video identifiers', () => {
  const text = handout(lesson);
  for (const part of ['1. Top', '0.520', '0.860', 'Pause here', '2. Address', '0.000'])
    expect(text).toContain(part);
  expect(text).not.toContain(clip.id);
});
it('identifies video bytes without trusting a filename or duration', async () => {
  const blob = (v: string) => new NodeBlob([v]) as unknown as Blob;
  const crypto = webcrypto.subtle as unknown as SubtleCrypto;
  const id = await identify(blob('sample'), crypto);
  expect(id).toMatch(/^[a-f0-9]{64}$/);
  expect(await identify(blob('sample'), crypto)).toBe(id);
  expect(await identify(blob('Sample'), crypto)).not.toBe(id);
  await expect(identify(blob(''), crypto)).rejects.toThrow();
});
it('reads only one bounded chunk at a time and includes the last byte', async () => {
  const seen: number[] = [];
  const blob = (tail: string) =>
    ({
      size: 8 * 1024 * 1024 + 1,
      slice(start: number, end: number) {
        seen.push(end - start);
        return new NodeBlob([start === 0 ? 'first' : tail]);
      },
    }) as unknown as Blob;
  const crypto = webcrypto.subtle as unknown as SubtleCrypto;
  expect(await identify(blob('a'), crypto)).not.toBe(await identify(blob('b'), crypto));
  expect(Math.max(...seen)).toBeLessThanOrEqual(8 * 1024 * 1024);
});
