import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { saveBlob } from '@/utils/saveBlob';
import type { Clip } from '../traceSamples';
import { EventSheet } from './EventSheet';

vi.mock('@/utils/saveBlob', () => ({ saveBlob: vi.fn() }));

it('limits selections and serializes labels as inert SVG text', async () => {
  const names = Array.from({ length: 11 }, (_, i) => 'evt-' + i);
  const label = '<script>alert(0)</script> & \u0000';
  const a: Clip = {
    source: 'patient', calibration: 'confidential', world: 'Z-up', convention: 'one',
    times: [1, 2], events: new Map(names.map((key) => [key, 0])),
    channels: new Map([['key', { label, unit: '1', frame: 'body', definition: 'ratio', values: [0, 1] }]]),
  };
  render(<EventSheet a={a} b={a} anchor={names[0]} channel="key" events={names} />);
  fireEvent.click(screen.getByRole('button', { name: 'Event Sheet' }));
  for (const name of names.slice(1, 10)) fireEvent.click(screen.getByLabelText('Include ' + name));
  expect(screen.getByLabelText('Include evt-10')).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'Save Event SVG' }));
  const xml = await vi.mocked(saveBlob).mock.lastCall![0].text();
  const doc = new DOMParser().parseFromString(xml, 'image/svg+xml');
  expect(doc.querySelector('parsererror, script, foreignObject, image, a')).toBeNull();
  expect(doc.documentElement.textContent).toContain('<script>alert(0)</script> &');
  expect(xml).not.toMatch(/patient|confidential/);
});
