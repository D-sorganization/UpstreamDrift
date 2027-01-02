import { expect, it } from 'vitest';
import { parseClip } from '../traceSamples';
import { sensitivity } from './sensitivity';
import { sessionHandout } from './handout';

function trial(last: number | null) {
  return parseClip({
    times: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    events: { top: 1, strike: 5 },
    provenance: {
      source: 'private-camera',
      calibration_id: 'private-name',
      world_frame: 'lab',
      convention: 'SI',
    },
    channels: {
      x: {
        definition: 'never export',
        frame: 'internal',
        unit: 'deg',
        values: [1, 2, 3, 42.56789, 4, last, 6],
      },
    },
  });
}

const data = sensitivity(
  trial(5),
  [trial(11), trial(6), trial(4), trial(null)],
  'x',
  'top',
  'strike',
  1,
);
const options = { data, selected: 1, all: false, cue: 'Slow the transition.' };
const page = (html: string) => new DOMParser().parseFromString(html, 'text/html');

it('uses title case for handout headings and labels while preserving supplied text and prose', () => {
  const label = 'wrist angle (deg)';
  const doc = page(sessionHandout({ ...options, data: { ...data, label } }));
  expect(doc.title).toBe('Swing Session');
  expect(doc.querySelector('header small')?.textContent).toBe('UpstreamDrift · Swing Session');
  expect(doc.querySelector('header > p')?.textContent).toBe(label + ' · Focus on Swing 2');
  expect(doc.querySelector('aside h2')?.textContent).toBe('Coach Cue');
  expect(doc.querySelector('aside p')?.textContent).toBe(options.cue);
  expect(doc.querySelector('body > h2')?.textContent).toBe('Shift Each Event by up to 1 Sample');
  expect(doc.body.textContent).toContain('Shared Scale');
  expect(doc.querySelector('footer')?.textContent).toContain('Sample indices start at zero.');
});

it('labels a shift of multiple samples in the heading', () => {
  const shifted = sensitivity(trial(5), [trial(6)], 'x', 'top', 'strike', 2);
  const doc = page(sessionHandout({ ...options, data: shifted, selected: 0 }));
  expect(doc.querySelector('body > h2')?.textContent).toBe('Shift Each Event by up to 2 Samples');
});

it('prints the chosen swing and reference with separately labelled session statistics', () => {
  const doc = page(sessionHandout(options));
  const text = doc.body.textContent;
  expect(text).toContain('3 of 4 Complete Swings');
  expect(text).toContain('Session Median');
  expect(text).toContain('Middle Half');
  expect(text).toContain('+4 deg');
  expect(text).toContain('Top → Strike');
  expect(text).toContain('Swing 2');
  expect(text).not.toContain('Swing 1');
  expect(text).toContain('Reference');
  expect(text).toContain('400 ms');
  expect(text).toContain('Sample Indices 1 → 5');
  expect(text).toContain('9/9 Timing Pairs');
  expect(text).toContain('Overlap');
  expect(text).toContain(options.cue);
  expect(doc.querySelectorAll('article')).toHaveLength(2);
  expect(doc.querySelectorAll('svg')).toHaveLength(2);
});

it('preserves exclusions in full sessions and never serializes file metadata or raw series', () => {
  const html = sessionHandout({ ...options, all: true });
  expect(html).not.toMatch(/private-camera|private-name|42\.56789|never export|internal/);
  const doc = page(html);
  expect(doc.querySelector('header > p')?.textContent).toBe('x · All Swings');
  expect(doc.querySelectorAll('article')).toHaveLength(5);
  expect(doc.querySelectorAll('svg')).toHaveLength(4);
  expect(doc.body.textContent).toContain('Swing 4');
  expect(doc.body.textContent).toContain('Gap at end');
  expect(doc.body.textContent).toContain('0/9');
  expect(() => sessionHandout({ ...options, selected: 4 })).toThrow(RangeError);
  expect(() => sessionHandout({ ...options, cue: 'x'.repeat(181) })).toThrow(RangeError);
});

it('keeps markup in coach notes, labels and units strictly textual', () => {
  const raw = '<img src=x> & <b>example</b>';
  const example = trial(9),
    other = trial(10);
  for (const clip of [example, other]) {
    const metric = clip.channels.get('x')!;
    metric.unit = raw;
    metric.label = raw;
  }
  const result = sensitivity(example, [other], 'x', 'top', 'strike', 1);
  const doc = page(sessionHandout({ ...options, data: result, selected: 0, cue: raw }));
  expect(doc.querySelector('img,b,script,iframe,a,link,object,form')).toBeNull();
  expect(doc.body.textContent?.split(raw).length).toBeGreaterThan(3);
  expect(doc.querySelector('meta[http-equiv]')?.getAttribute('content')).toContain(
    "default-src 'none'",
  );
  expect(doc.body.textContent).toContain('Three complete swings');
});
