import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, it, vi } from 'vitest';
import provenance from '../../../../assets/club_heads/provenance.json';
import { loadClubHead } from './clubHeadAssets';

it('fetches the unchanged canonical driver as STL bytes', async () => {
  const entry = provenance.heads['Driver 10.5°'];
  const bytes = readFileSync(resolve(__dirname, '../../../..', entry.path));
  expect(createHash('sha256').update(bytes).digest('hex')).toBe(entry.sha256);
  const fetcher = vi.fn(async () => new Response(new Uint8Array(bytes)));
  vi.stubGlobal('fetch', fetcher);
  try {
    const head = await loadClubHead('driver');
    expect(fetcher).toHaveBeenCalledWith(expect.stringContaining('gs3dx_driver_head.stl'));
    expect(head.positions.length).toBe(entry.triangles * 9);
  } finally {
    vi.unstubAllGlobals();
  }
});
