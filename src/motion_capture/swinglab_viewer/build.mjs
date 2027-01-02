/** Bundle the SwingLab viewer into one offline HTML file (#17960). */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { realpathSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { readSourceUtf8, resolveSafeOutputPath } from '../rw3_viewer/build.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const THREE_DIR = path.resolve(HERE, '../../apps/putting_studio/vendor');
/** Three.js r128, pinned in src/apps/putting_studio/vendor/README.md. */
const THREE_SHA256 = '9274bbcec8d96168626c732b5d31c775aa8cfb7eaa0599bec0c175908a2c1ce2';
/** Dependency order. All modules share one inline scope, so top-level names must be unique. */
export const MODULES = Object.freeze(['../rw3_viewer/core.mjs', 'metrics.mjs', 'axial.mjs', 'quaternion.mjs', 'traces.mjs', 'gap_fill.mjs', 'trace_view.mjs', 'delivery.mjs', 'backdrop.mjs', 'inspector.mjs', 'trace_drawer.mjs', 'camera_presets.mjs', 'kinematics.mjs', 'pins.mjs', 'planes.mjs', 'compare.mjs', 'coaching.mjs', 'coach_view.mjs', 'cohort.mjs', 'cohort_view.mjs', 'export.mjs', 'playback.mjs', 'app.mjs', 'comparison.mjs']);
const BUNDLE_MARKER = '<!-- bundle -->';
const LAYER_MODULES = ['rigid_fit.mjs', 'capture.mjs', 'club.mjs', 'motion_layers.mjs', 'layer_controls.mjs', 'mixer.mjs', 'library.mjs', 'lights.mjs', 'grip.mjs', 'grip_controls.mjs', 'fit.mjs', 'canonical.mjs'];

/** Drop relative imports, which the shared scope already satisfies. Line ends become LF. */
export function inlineModule(source, name) {
  const text = source.replaceAll('\r\n', '\n').replace(/^import \{[^}]*\} from '\.[^']*';\n/gm, '');
  if (/^\s*import\b/m.test(text)) throw new Error(`Module '${name}' has an import that cannot be inlined.`);
  return text;
}

/** Write the viewer under `baseDir` and return its path. */
export function buildSwingLabHtml({ outputPath = 'SwingLab_Viewer.html', baseDir = process.cwd() } = {}) {
  const target = resolveSafeOutputPath(outputPath, baseDir);
  const three = readSourceUtf8(THREE_DIR, 'three.min.js');
  if (createHash('sha256').update(three).digest('hex') !== THREE_SHA256) throw new Error('Vendored three.min.js does not match its pinned SHA-256.');
  const repoRoot = path.resolve(HERE, '../../..');
  const pyPath = [repoRoot, path.join(repoRoot, 'src'), path.join(repoRoot, 'vendor', 'ud-tools', 'src'), process.env.PYTHONPATH]
    .filter(Boolean)
    .join(path.delimiter);
  const pythonBin = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
  const table = execFileSync(pythonBin, ['-m', 'src.motion_capture.swinglab_viewer.frames'],
    {cwd: repoRoot, env: {...process.env, PYTHONPATH: pyPath}, encoding: 'utf8', windowsHide: true});
  const model = execFileSync(pythonBin, ['-m', 'src.motion_capture.swinglab_viewer.canonical', '--assets'],
    {cwd: repoRoot, env: {...process.env, PYTHONPATH: pyPath}, encoding: 'utf8', windowsHide: true, maxBuffer: 64*1024*1024});
  // The layer controller needs the viewer's track and pose helpers before app startup.
  const modules = MODULES.flatMap(name => name === 'app.mjs' ? [...LAYER_MODULES, name] : [name]);
  const script = 'const assets='+model+';\n'+modules.map((name) => inlineModule(readSourceUtf8(HERE, name), name)).join('\n').replace('/* frame-table */', table);
  if (/<\/script|<!--/i.test(script)) throw new Error('Unsafe inline script boundary');
  const [head, tail] = readSourceUtf8(HERE, 'swinglab.html').split(BUNDLE_MARKER);
  if (tail === undefined) throw new Error(`Template 'swinglab.html' is missing '${BUNDLE_MARKER}'.`);
  writeFileSync(target, `${head}<script>${three}</script>\n<script type="module">\n${script}\n</script>${tail}`, {encoding:'utf8',flag:process.env.SWINGLAB_EXCLUSIVE ? 'wx' : 'w'});
  return target;
}

if (process.argv[1] && realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))) {
  buildSwingLabHtml({ outputPath: process.argv[2] });
}
