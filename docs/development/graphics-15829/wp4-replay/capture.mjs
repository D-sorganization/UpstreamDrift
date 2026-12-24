/**
 * Render the real Scene3D replay path in Chromium and record what ran (#15829 WP-4).
 *
 *   node docs/development/graphics-15829/wp4-replay/capture.mjs INPUT_DIR
 *
 * INPUT_DIR comes from build_inputs.py. Needs `npm ci` in ui/. CHROMIUM_PATH
 * overrides the browser. Writes the PNGs and manifest.json next to this file.
 * SwiftShader timings are software rendering, never target-hardware FPS.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '../../../..');
const UI = path.join(REPO, 'ui');
const INPUT = path.resolve(process.argv[2]);
const load = id => import(pathToFileURL(createRequire(path.join(UI, 'package.json')).resolve(id)));
const sha256 = data => createHash('sha256').update(data).digest('hex');
const git = (...args) => execFileSync('git', ['-C', REPO, ...args], { encoding: 'utf8' }).trim();

const inputs = JSON.parse(readFileSync(path.join(INPUT, 'inputs.json'), 'utf8'));
if (git('status', '--porcelain', '--', 'ui')) throw new Error('Commit ui/ first: the manifest names its commit');

const PAGE = '<!doctype html><style>html,body,#root{margin:0;height:100%}</style><div id="root"></div>'
  + '<script type="module" src="/@id/virtual:replay-evidence"></script>';
// Everything below runs in the page and only observes Scene3D from outside.
const HARNESS = `
import { createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { _roots } from '@react-three/fiber';
import * as THREE from 'three';
import '/src/index.css';
import { Scene3D } from '/src/components/visualization/Scene3D';
import { parseReplayRecording, replayTransformToThree, sampleReplayPose } from '/src/replay/pose';
const recording = parseReplayRecording(await (await fetch('/evidence/recording.json')).json());
const root = createRoot(document.getElementById('root'));
let metrics = [], shown, bindings;
window.show = (seconds, avatar, preset, seq) => {
  metrics = []; shown = seconds; bindings = avatar?.bindings;
  root.render(createElement(Scene3D, {
    engine: 'mujoco', frame: null, cameraCommand: { preset, seq },
    replay: { recording, seconds, avatar, onMetrics: m => metrics.push(m) },
  }));
};
window.read = () => {
  const state = [..._roots.values()][0]?.store.getState();
  if (!state) return null;
  const { scene, camera, gl } = state;
  let skinnedMeshes = 0, markerMeshes = 0;
  scene.traverse(o => {
    skinnedMeshes += o.isSkinnedMesh ? 1 : 0;
    markerMeshes += o.isMesh && o.userData.replayTrack ? 1 : 0; // rig tracks tag bones, not meshes
  });
  const pose = sampleReplayPose(recording, shown);
  const error = name => track => {
    const node = scene.getObjectByName(name(track));
    if (!node) return Infinity;
    return node.getWorldPosition(new THREE.Vector3()).distanceTo(replayTransformToThree(pose[track]).position);
  };
  return {
    metrics, skinnedMeshes, markerMeshes,
    environment: !!scene.environment,
    maxNodeErrorM: bindings ? Math.max(...Object.keys(bindings).map(error(t => bindings[t]))) : null,
    camera: { position: camera.position.toArray(), quaternion: camera.quaternion.toArray(), fovDeg: camera.fov },
    exposure: gl.toneMappingExposure, toneMapping: gl.toneMapping, outputColorSpace: gl.outputColorSpace, pixelRatio: gl.getPixelRatio(),
    renderer: gl.getContext().getParameter(gl.getContext().getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL),
  };
};
window.ready = true;
`;

const served = [];
const evidence = {
  name: 'replay-evidence',
  resolveId: id => (id === 'virtual:replay-evidence' ? path.join(UI, 'src/__replay-evidence.js') : null),
  load: id => (id === path.join(UI, 'src/__replay-evidence.js') ? HARNESS : null),
  configureServer(server) {
    server.middlewares.use((req, res, next) => {
      if (req.url === '/evidence/') {
        res.setHeader('content-type', 'text/html');
        return res.end(PAGE);
      }
      const name = req.url.match(/^\/evidence\/(golfer\.glb|recording\.json)$/)?.[1];
      if (!name) return next();
      const body = readFileSync(path.join(INPUT, name));
      served.push({ name, sha256: sha256(body) });
      return res.end(body);
    });
  },
};

const { createServer } = await load('vite');
const playwright = await load('@playwright/test');
const chromium = playwright.chromium ?? playwright.default.chromium;
const server = await createServer({
  root: UI, configFile: path.join(UI, 'vite.config.ts'), plugins: [evidence],
  server: { port: 5199, hmr: false }, logLevel: 'error',
});
await server.listen();
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});

async function capture(run) {
  const from = served.length;
  const page = await browser.newPage({ viewport: { width: run.width, height: run.height }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  await page.goto('http://localhost:5199/evidence/');
  await page.waitForFunction(() => window.ready, null, { timeout: 60_000 });
  const avatar = run.loader
    ? { url: '/evidence/golfer.glb', bindings: inputs.bindings, sizeBytes: inputs.glb.bytes } : undefined;
  const shots = [];
  for (const [i, event] of run.events.entries()) {
    await page.evaluate(a => window.show(...a), [inputs.events[event] / 1000, avatar, run.camera, i + 1]);
    // Two whole telemetry windows at this pose, with the rig (or markers) and HDR in place.
    await page.waitForFunction(
      loader => { const s = window.read(); return s?.environment && s.metrics.length >= 2 && (!loader || s.skinnedMeshes > 0); },
      run.loader, { timeout: 60_000, polling: 250 },
    );
    const state = await page.evaluate(() => window.read());
    const png = await page.locator('canvas').screenshot();
    const file = `${run.name}-${event}.png`;
    writeFileSync(path.join(HERE, file), png);
    const { fps, ...telemetry } = state.metrics.at(-1);
    shots.push({ file, sha256: sha256(png), event, ...state, metrics: undefined, telemetry, softwareFpsNotATarget: fps });
  }
  await page.close();
  const files = served.slice(from);
  return { ...run, served: files, pageErrors: errors, shots };
}

const events = Object.keys(inputs.events);
const runs = [];
for (const run of [
  // 'follow' tracks the recorded pelvis from the default (3, 2, 3) offset.
  { name: 'rig-1280', loader: true, width: 1280, height: 720, camera: 'follow', events },
  { name: 'markers-1280', loader: false, width: 1280, height: 720, camera: 'follow', events: ['impact'] },
  { name: 'rig-follow-club-1280', loader: true, width: 1280, height: 720, camera: 'follow_club', events: ['top'] },
  { name: 'rig-390', loader: true, width: 390, height: 844, camera: 'follow', events: ['impact'] },
]) runs.push(await capture(run));

const shots = runs.flatMap(r => r.shots);
const checks = {
  loaderRunsServedTheGlb: runs.filter(r => r.loader).every(r => r.served.some(f => f.sha256 === inputs.glb.sha256)),
  markerRunNeverFetchedTheGlb: runs.filter(r => !r.loader).every(r => r.served.every(f => f.name !== 'golfer.glb')),
  loaderRunsDrawSkinnedMeshes: runs.every(r => r.shots.every(s => s.skinnedMeshes === (r.loader ? inputs.glb.skins : 0))),
  everyNodeWithinOneMicron: runs.filter(r => r.loader).every(r => r.shots.every(s => s.maxNodeErrorM < 1e-6)),
  onlyUnboundTracksUseMarkers: runs.every(r => r.shots.every(s => s.markerMeshes === (r.loader ? 1 : Object.keys(inputs.bindings).length + 1))),
  allImagesDiffer: new Set(shots.map(s => s.sha256)).size === shots.length,
  noPageErrors: runs.every(r => r.pageErrors.length === 0),
};
const manifest = {
  issue: 15829, uiCommit: git('rev-parse', 'HEAD'), uiTree: git('rev-parse', 'HEAD:ui'),
  inputs, chromium: browser.version(), checks, runs,
};
writeFileSync(path.join(HERE, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
await browser.close();
await server.close();
process.stdout.write(`${JSON.stringify(checks, null, 2)}\n`);
if (Object.values(checks).includes(false)) process.exitCode = 1;
