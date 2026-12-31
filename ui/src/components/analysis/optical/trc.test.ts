import { describe, it, expect } from 'vitest';
import { parseTrc, MAX_FILE_BYTES } from './trc';
import { fileText } from './optical.fixture';

describe('OpenSim TRC review', () => {
  it('reads repository writer labels, absolute frame numbers and the actual sample clock', () => {
    const clip = parseTrc(fileText());
    expect(clip.names).toEqual(['LAnkleOut', 'RAnkleOut', 'LWristTop']);
    expect(clip.rate).toBe(100);
    expect(clip.frames.map((f) => f.id)).toEqual([7, 8, 9]);
    expect(clip.frames.map((f) => f.time)).toEqual([0.4, 0.41, 0.42]);
    expect(clip.frames[1].points[2]).toEqual([0, 1, 1]);
  });
  it('handles CRLF, a BOM, optional trailing label tabs, metric conversion and incomplete observations', () => {
    const input = fileText()
      .replace('3\tm\t', '3\tmm\t')
      .replace('0\t1\t1', '0\tNaN\t1')
      .replace('\t2\t1\t1', '\t2\t\t')
      .replace('LWristTop\t\t', 'LWristTop')
      .replace(/\n/g, '\r\n');
    const clip = parseTrc('\ufeff' + input);
    expect(clip.frames[0].points[2]).toEqual([-0.002, 0.001, 0.001]);
    expect(clip.frames[1].points[2]).toBeNull();
    expect(clip.frames[2].points[2]).toBeNull();
  });
  it.each([
    ['PathFileType', 'invalid', /TRC/],
    ['(X/Y/Z)', '(X/Z/Y)', /TRC/],
    ['DataRate', 'Time', /metadata/i],
    ['100\t100', '0\t100', /rate/i],
    ['3\tm\t', '3\tcm\t', /units/i],
    ['3\t3\tm', '2\t3\tm', /frame count/i],
    ['3\t3\tm', '3\t4\tm', /label/i],
    ['RAnkleOut', 'LAnkleOut', /unique/i],
    ['9\t0.42', '9\t1e307', /time/i],
    ['-2\t1\t1', '1e307\t1\t1', /coordinate/i],
    ['Y2', 'Z2', /axes/i],
    ['9\t0.42', '8\t0.42', /frame number/i],
    ['9\t0.42', '9\t0.41', /time/i],
    ['9\t0.42', '9\tInfinity', /time/i],
    ['\t2\t1\t1\n', '\t2\t1\n', /columns/i],
    ['-2\t1\t1', '0xFF\t1\t1', /coordinate/i],
    ['-2\t1\t1', '1e500\t1\t1', /coordinate/i],
  ])('rejects malformed %s → %s', (from, to, reason) => {
    expect(() => parseTrc(fileText().replace(from, to))).toThrow(reason);
  });
  it('limits input before allocating marker arrays', () => {
    expect(() => parseTrc('x'.repeat(MAX_FILE_BYTES + 1))).toThrow(/size/i);
  });
});
