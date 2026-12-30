import type { SwingReportViewResponse } from '@/api/swingReport';
import catalog from './choiceCatalog.json';

type Key = keyof typeof catalog;
const schema = 'upstreamdrift.plot-choices.v1';
export const choiceSizeLimit = 4096;

function known(key: unknown): key is Key {
  return typeof key === 'string' && Object.prototype.hasOwnProperty.call(catalog, key);
}

/** Only the shared report model can match a local row to a portable key. */
export function choiceKeys(view: SwingReportViewResponse) {
  const mapping = view.plot_choice_keys;
  if (!mapping || typeof mapping !== 'object' || Array.isArray(mapping)) return null;
  const keys = new Map<string, Key>();
  const seen = new Set<Key>();
  for (const { enabled, plot_id: id } of view.rows) {
    if (!enabled || !Object.prototype.hasOwnProperty.call(mapping, id)) continue;
    const key = mapping[id];
    if (!known(key) || seen.has(key) || keys.has(id)) return null;
    keys.set(id, key);
    seen.add(key);
  }
  return keys;
}

export function encodeChoices(keys: Map<string, Key>, selected: string[]) {
  const plots = selected.map((id) => keys.get(id));
  if (!plots.length || plots.includes(undefined) || new Set(plots).size !== plots.length) return null;
  return new Blob([JSON.stringify({ schema, plots }) + '\n'], { type: 'application/json' });
}

export function decodeChoices(buffer: ArrayBuffer): Key[] {
  if (buffer.byteLength > choiceSizeLimit) throw new RangeError('Plot choices exceed 4 KiB');
  const text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(buffer);
  const data: unknown = JSON.parse(text);
  // The schema tag and every permitted ID are colon-free. Exactly two
  // separators also rejects repeated keys that JSON.parse would collapse.
  if (!data || typeof data !== 'object'
      || text.split(':').length !== 3 || Object.keys(data).length !== 2
      || !('schema' in data) || data.schema !== schema || !('plots' in data)
      || !Array.isArray(data.plots) || !data.plots.length || !data.plots.every(known)
      || new Set(data.plots).size !== data.plots.length) {
    throw new TypeError('Invalid plot choices');
  }
  return data.plots;
}

export function previewChoices(keys: Map<string, Key>, requested: Key[]) {
  const matches = [...keys].filter(([, key]) => requested.includes(key));
  const found = new Set(matches.map(([, key]) => key));
  return {
    ids: matches.map(([id]) => id),
    available: matches.map(([, key]) => catalog[key]),
    missing: requested.filter((key) => !found.has(key)).map((key) => catalog[key]),
  };
}
