import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import * as THREE from 'three';

vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => <div data-testid="canvas-mock">{children}</div>,
}));
vi.mock('@react-three/drei', () => ({
  OrbitControls: () => <div data-testid="orbit-controls-mock" />,
  Grid: () => <div data-testid="grid-mock" />,
}));

import { ISP_COORDINATE_FRAME, ISP_SCENE_SCHEMA_VERSION, parseIspSceneV1, worldBasisToThreeMatrix, zUpToThreeYUp } from '@/types/ispScene';
import type { IspSceneV1 } from '@/types/ispScene';
import { IspStaticScene, buildFspQuadGeometry, buildIspDiscGeometry, buildIspWedgeArcGeometry } from './IspStaticScene';
import nominalSweepFixture from './fixtures/ispNominalSweep.v1.json';

function assertFiniteAttr(attr: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): void {
  for (let i = 0; i < attr.count; i += 1) {
    expect(Number.isFinite(attr.getX(i))).toBe(true);
    expect(Number.isFinite(attr.getY(i))).toBe(true);
    expect(Number.isFinite(attr.getZ(i))).toBe(true);
  }
}

describe('ispScene coordinate transform & validation', () => {
  it('maps world_z_up to right-handed Three.js Y-up with det = +1', () => {
    const ex = zUpToThreeYUp([1, 0, 0]);
    const ey = zUpToThreeYUp([0, 1, 0]);
    const ez = zUpToThreeYUp([0, 0, 1]);
    expect(ex.toArray()).toEqual([1, 0, 0]);
    expect(ey.toArray()).toEqual([0, 0, -1]);
    expect(ez.toArray()).toEqual([0, 1, 0]);
    expect(worldBasisToThreeMatrix([1, 0, 0], [0, 1, 0], [0, 0, 1]).determinant()).toBeCloseTo(1, 9);
    expect(new THREE.Vector3().crossVectors(ex, ey).distanceTo(ez)).toBeCloseTo(0, 9);
  });

  it('validates pinned ispNominalSweep.v1.json and rejects invalid payloads', () => {
    const scene = parseIspSceneV1(nominalSweepFixture);
    expect(scene.schema_version).toBe(ISP_SCENE_SCHEMA_VERSION);
    expect(scene.coordinate_frame).toBe(ISP_COORDINATE_FRAME);
    expect(scene.frames.length).toBeGreaterThanOrEqual(5);
    expect(scene.fsp).not.toBeNull();
    expect(() => parseIspSceneV1({ ...nominalSweepFixture, schema_version: 'isp_scene.v2' })).toThrow(/schema_version/i);
    expect(() => parseIspSceneV1({ ...nominalSweepFixture, coordinate_frame: 'y_up' })).toThrow(/coordinate_frame/i);
    expect(() => parseIspSceneV1({ ...nominalSweepFixture, frames: [scene.frames[1], scene.frames[0]] })).toThrow(/monotonic/i);
    expect(() => parseIspSceneV1({ ...nominalSweepFixture, frames: [{ ...scene.frames[0], shaft_s: [0, 0, -2] }] })).toThrow(/unit/i);
    expect(() => parseIspSceneV1({ ...nominalSweepFixture, frames: [{ ...scene.frames[0], tangent_t: scene.frames[0].shaft_s }] })).toThrow(/orthogonal/i);
    expect(() => parseIspSceneV1({ ...nominalSweepFixture, fsp: { ...scene.fsp!, rmse_m: -0.1 } })).toThrow(/non-negative/i);
    const degenerate = parseIspSceneV1({
      ...nominalSweepFixture,
      frames: [scene.frames[0], { ...scene.frames[0], t_s: scene.frames[0].t_s + 0.01, valid: false, tangent_t: [0, 0, 0], normal_n: [0, 0, 0], degeneracy_flags: ['low_tip'] }],
    });
    expect(degenerate.frames[1].valid).toBe(false);
  });
});

describe('ISP BufferGeometry builders', () => {
  const scene: IspSceneV1 = parseIspSceneV1(nominalSweepFixture);
  const frame = scene.frames[2];
  const fsp = scene.fsp!;

  it('builds disc geometry with finite vertices/normals in (shaft_s, tangent_t) at hub_m', () => {
    const geom = buildIspDiscGeometry(frame, { radiusM: 0.75, segments: 24 });
    const pos = geom.getAttribute('position');
    const norm = geom.getAttribute('normal');
    expect(pos.count).toBe(25);
    expect(norm.count).toBe(25);
    expect(geom.getIndex()?.count).toBe(72);
    assertFiniteAttr(pos);
    assertFiniteAttr(norm);
    const hub = zUpToThreeYUp(frame.hub_m);
    const nExp = zUpToThreeYUp(frame.normal_n).normalize();
    for (let i = 1; i < pos.count; i += 1) {
      const offset = new THREE.Vector3(pos.getX(i), pos.getY(i), pos.getZ(i)).sub(hub);
      expect(offset.length()).toBeCloseTo(0.75, 5);
      expect(offset.dot(nExp)).toBeCloseTo(0, 5);
    }
    expect(Math.abs(new THREE.Vector3(norm.getX(0), norm.getY(0), norm.getZ(0)).dot(nExp))).toBeCloseTo(1, 5);
    geom.dispose();
  });

  it('builds wedge arc geometry centered on shaft_s sweeping across tangent_t', () => {
    const geom = buildIspWedgeArcGeometry(frame, { radiusM: 0.9, halfAngleDeg: 30, segments: 16 });
    const pos = geom.getAttribute('position');
    expect(pos.count).toBe(18);
    expect(geom.getIndex()?.count).toBe(48);
    assertFiniteAttr(pos);
    assertFiniteAttr(geom.getAttribute('normal'));
    const expMid = zUpToThreeYUp(frame.hub_m).addScaledVector(zUpToThreeYUp(frame.shaft_s).normalize(), 0.9);
    expect(new THREE.Vector3(pos.getX(9), pos.getY(9), pos.getZ(9)).distanceTo(expMid)).toBeCloseTo(0, 5);
    geom.dispose();
  });

  it('builds Kwon FSP quad centered at origin_m in (in_plane_x, in_plane_y)', () => {
    const geom = buildFspQuadGeometry(fsp, { halfWidthM: 1.4, halfHeightM: 1.1 });
    const pos = geom.getAttribute('position');
    expect(pos.count).toBe(4);
    expect(geom.getIndex()?.count).toBe(6);
    assertFiniteAttr(pos);
    assertFiniteAttr(geom.getAttribute('normal'));
    const origin = zUpToThreeYUp(fsp.origin_m);
    const xAx = zUpToThreeYUp(fsp.in_plane_x).normalize();
    const yAx = zUpToThreeYUp(fsp.in_plane_y).normalize();
    for (let i = 0; i < 4; i += 1) {
      const rel = new THREE.Vector3(pos.getX(i), pos.getY(i), pos.getZ(i)).sub(origin);
      expect(Math.abs(rel.dot(xAx))).toBeCloseTo(1.4, 5);
      expect(Math.abs(rel.dot(yAx))).toBeCloseTo(1.1, 5);
    }
    geom.dispose();
  });
});

describe('<IspStaticScene /> component', () => {
  const scene: IspSceneV1 = parseIspSceneV1(nominalSweepFixture);
  beforeEach(() => { vi.clearAllMocks(); });

  it('toggles disc, wedge, fsp, and disc+fsp modes via accessible radio controls', () => {
    const onModeChange = vi.fn();
    const { container } = render(<IspStaticScene scene={scene} frameIndex={0} onModeChange={onModeChange} />);
    expect(screen.getByRole('radiogroup', { name: /isp view mode/i })).toBeInTheDocument();
    expect(container.querySelector('mesh[name="isp-disc-mesh"]')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('radio', { name: /wedge/i }));
    expect(onModeChange).toHaveBeenCalledWith('wedge');
    expect(container.querySelector('mesh[name="isp-wedge-mesh"]')).toBeInTheDocument();
    expect(container.querySelector('mesh[name="isp-disc-mesh"]')).toBeNull();

    fireEvent.click(screen.getByRole('radio', { name: /^fsp$/i }));
    expect(onModeChange).toHaveBeenCalledWith('fsp');
    expect(container.querySelector('mesh[name="fsp-quad-mesh"]')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('radio', { name: /disc \+ fsp/i }));
    expect(onModeChange).toHaveBeenCalledWith('disc+fsp');
    expect(container.querySelector('mesh[name="isp-disc-mesh"]')).toBeInTheDocument();
    expect(container.querySelector('mesh[name="fsp-quad-mesh"]')).toBeInTheDocument();
  });

  it('uses DoubleSide materials and handles invalid frames safely', () => {
    const { container } = render(<IspStaticScene scene={scene} frameIndex={0} mode="disc+fsp" />);
    const materials = container.querySelectorAll('meshStandardMaterial');
    expect(materials.length).toBeGreaterThanOrEqual(2);
    materials.forEach((m) => expect(m.getAttribute('side')).toBe(String(THREE.DoubleSide)));

    const badScene: IspSceneV1 = { ...scene, frames: [{ ...scene.frames[0], valid: false, degeneracy_flags: ['low_tip'] }] };
    const { container: bad } = render(<IspStaticScene scene={badScene} frameIndex={0} mode="disc" />);
    expect(bad.querySelector('mesh[name="isp-disc-mesh"]')).toBeNull();
    expect(screen.getByText(/invalid|degenerate/i)).toBeInTheDocument();
  });
});
