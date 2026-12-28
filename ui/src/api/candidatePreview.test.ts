import { expect, it, vi } from 'vitest';
import { fetchCandidatePreviewFrame } from './matchedSwings';
import { launcherFetch } from './launcherFetch';
import { getApiBase } from './backend';
vi.mock('./launcherFetch', () => ({ launcherFetch: vi.fn() }));
vi.mock('./backend', () => ({ getApiBase: vi.fn() }));

it.each(['', 'http://127.0.0.1:8000'])('works with browser and desktop API base %s', async (base) => {
  vi.mocked(getApiBase).mockReturnValue(base);
  vi.mocked(launcherFetch).mockResolvedValue(
    Response.json({ id: 'a/b', frame_index: 7, frame_count: 10, joints: [] }),
  );
  await fetchCandidatePreviewFrame('a/b', 7);
  expect(vi.mocked(launcherFetch).mock.lastCall?.[0]).toBe(
    base + '/api/v1/matched-swings/a%2Fb/candidate?preview_frame=7',
  );
});
it.each([NaN, Infinity, -1, 0.3])('rejects invalid indices before fetching %s', async (i) => {
  vi.mocked(launcherFetch).mockClear();
  await expect(fetchCandidatePreviewFrame('id', i)).rejects.toThrow(RangeError);
  expect(launcherFetch).not.toHaveBeenCalled();
});
