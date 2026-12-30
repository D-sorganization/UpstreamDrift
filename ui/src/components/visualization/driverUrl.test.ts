import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Mesh, Vector3 } from 'three';
import { expect, it, vi } from 'vitest';
import provenance from '../../../../assets/club_heads/provenance.json';
import { driverTipHeight, loadClubHead } from './clubHeadAssets';
import { worldUpInClubFrame } from './clubHeadGeometry';

it('seats the driver on its integrated bore with the sole grounded', async () => {
  const entry = provenance.cad_pipeline_assets['driver-head-460cc'];
  const file = entry.files.glb;
  const bytes = readFileSync(resolve(__dirname, '../../../..', file.path));
  expect(createHash('sha256').update(bytes).digest('hex')).toBe(file.sha256);
  const fetcher = vi.fn(async () => new Response(new Uint8Array(bytes)));
  vi.stubGlobal('fetch', fetcher);
  try {
    const head = await loadClubHead('driver');
    expect(fetcher).toHaveBeenCalledWith(expect.stringContaining('driver-head-460cc.glb'));
    if (!('scene' in head)) throw new Error('missing integrated head');
    const { scene, spec } = head;
    expect(spec.lieDeg).toBe(58);
    expect(spec.loftDeg).toBe(10.5);
    scene.updateMatrixWorld(true);
    const tip = new Vector3(0, 0, entry.bore_floor_m).applyMatrix4(scene.matrixWorld);
    expect(tip.distanceTo(new Vector3(0, driverTipHeight, 0))).toBeLessThan(1e-8);
    const up = new Vector3(...worldUpInClubFrame(spec.lieDeg));
    const materials: string[] = [];
    let low = Infinity;
    let count = 0;
    let toe = 0;
    let rim = 0;
    scene.traverse((mesh) => {
      if (!(mesh instanceof Mesh)) return;
      materials.push(mesh.material.name);
      const positions = mesh.geometry.getAttribute('position');
      expect(mesh.geometry.getAttribute('normal').count).toBe(positions.count);
      count += positions.count;
      const point = new Vector3();
      for (let i = 0; i < positions.count; i++) {
        point.fromBufferAttribute(positions, i).applyMatrix4(mesh.matrixWorld);
        low = Math.min(low, point.dot(up));
        toe = Math.max(toe, point.z);
        if (Math.abs(point.y - entry.sole_to_origin_m - entry.bore_top_m) < 1e-7) {
          rim = Math.max(rim, Math.hypot(point.x, point.z));
        }
      }
    });
    expect(materials).toEqual(entry.materials);
    expect(count).toBe(3 * entry.triangle_count);
    expect(low).toBeCloseTo(0, 7);
    expect(toe).toBeGreaterThan(0.10);
    expect(rim).toBeCloseTo(0.0059, 7);
  } finally {
    vi.unstubAllGlobals();
  }
});
