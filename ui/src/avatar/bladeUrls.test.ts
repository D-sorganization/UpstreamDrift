// @vitest-environment node
import { resolve } from 'node:path';
import { build, type Rollup } from 'vite';
import { expect, it } from 'vitest';
import { bladeFinishes } from './materials';

// The packaged app's CSP `connect-src` rejects `data:`, so STLLoader cannot
// fetch a mesh that Vite inlined (#15829).
it('emits every blade mesh as a file in the production build', async () => {
  const result = await build({
    configFile: false,
    logLevel: 'silent',
    resolve: { alias: { '@': resolve(__dirname, '..') } },
    build: {
      write: false,
      minify: false,
      rollupOptions: {
        input: resolve(__dirname, 'BladePutter.tsx'),
        preserveEntrySignatures: 'strict',
        external: id => /^(react|three)(\/|$)/.test(id),
      },
    },
  });
  const { output } = (Array.isArray(result) ? result[0] : result) as Rollup.RollupOutput;
  const code = output.map(file => (file.type === 'chunk' ? file.code : '')).join('\n');
  const meshes = output.filter(file => file.fileName.endsWith('.stl'));

  expect(code).not.toContain('data:model/stl');
  expect(meshes).toHaveLength(Object.keys(bladeFinishes).length);
}, 60_000);
