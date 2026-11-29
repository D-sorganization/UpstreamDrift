import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import * as THREE from 'three';

vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => <div data-testid="isp-canvas-mock">{children}</div>,
}));
vi.mock('@react-three/drei', () => ({
  OrbitControls: () => <div data-testid="isp-orbit-controls" />,
  Line: ({ points }: { points: number[][] }) => <div data-testid="isp-line-mock" data-points={points?.length ?? 0} />,
}));

import fixtures from './fixtures/ispDynamicFixtures.v1.json';
import {
  buildDynamicRibbonSegments,
  buildMacKenzieArrowSpecs,
  formatIspReadout,
  vec3ToThreeYUp,
  type IspDynamicSceneData,
} from './ispDynamicGeometry';
import { IspDynamicScene } from './IspDynamicScene';

const invalidGapsScene = fixtures.invalidGaps as unknown as IspDynamicSceneData;
const twistScene = fixtures.fixedShaftHubTwist as unknown as IspDynamicSceneData;

describe('vec3ToThreeYUp', () => {
  it('applies right-handed Z-up (x, y, z) to Y-up (x, z, -y)', () => {
    const v = vec3ToThreeYUp([1, 2, 3]);
    expect([v.x, v.y, v.z]).toEqual([1, 3, -2]);
  });
});

describe('buildDynamicRibbonSegments', () => {
  it('splits ribbon strips cleanly across invalid frames and single-frame runs', () => {
    const segments = buildDynamicRibbonSegments(invalidGapsScene.frames, { maxGapS: 0.05, halfWidthM: 0.05 });
    expect(segments).toHaveLength(2);
    expect(segments.map((s) => s.frameIndices)).toEqual([[0, 1], [4, 5]]);
    for (const seg of segments) {
      expect((seg.geometry.getAttribute('position') as THREE.BufferAttribute).count).toBe(4);
      expect(seg.geometry.getIndex()?.count).toBe(6);
    }
    const single = buildDynamicRibbonSegments([invalidGapsScene.frames[0], invalidGapsScene.frames[2]], { maxGapS: 0.05, halfWidthM: 0.05 });
    expect(single).toHaveLength(1);
    expect(single[0].geometry.getIndex()?.count).toBe(6);
  });

  it('splits ribbon strips cleanly when dt exceeds maxGapS', () => {
    const gapped = [...twistScene.frames.slice(0, 2), { ...twistScene.frames[2], t_s: 0.2 }, { ...twistScene.frames[3], t_s: 0.21 }];
    const segments = buildDynamicRibbonSegments(gapped, { maxGapS: 0.05, halfWidthM: 0.05 });
    expect(segments.map((s) => s.frameIndices)).toEqual([[0, 1], [2, 3]]);
  });

  it('twists strip cross-sections along rotating tangent_t/normal_n when shaft_s is fixed', () => {
    const segments = buildDynamicRibbonSegments(twistScene.frames, { maxGapS: 0.05, halfWidthM: 0.05 });
    expect(segments).toHaveLength(1);
    const pos = segments[0].geometry.getAttribute('position') as THREE.BufferAttribute;
    expect(pos.count).toBe(12);
    const edge0 = new THREE.Vector3(pos.getX(1) - pos.getX(0), pos.getY(1) - pos.getY(0), pos.getZ(1) - pos.getZ(0));
    const edge5 = new THREE.Vector3(pos.getX(11) - pos.getX(10), pos.getY(11) - pos.getY(10), pos.getZ(11) - pos.getZ(10));
    expect(edge0.length()).toBeCloseTo(0.1, 5);
    expect(edge5.length()).toBeCloseTo(0.1, 5);
    expect(edge0.clone().normalize().dot(edge5.clone().normalize())).toBeLessThan(0.5);
  });
});

describe('buildMacKenzieArrowSpecs', () => {
  it('flips direction when signed force is negative and marks zero/invalid states', () => {
    const negArrows = buildMacKenzieArrowSpecs(invalidGapsScene.frames[0], { scaleMPerN: 0.01, maxLengthM: 0.5 });
    expect(negArrows.map((a) => a.component)).toEqual(['F_s', 'F_t', 'F_n']);
    expect(negArrows[0].clamped).toBe(true);
    expect(negArrows[0].lengthM).toBeCloseTo(0.5, 6);
    expect(negArrows[2]).toMatchObject({ state: 'active', sign: -1 });
    expect(negArrows[2].direction.dot(vec3ToThreeYUp(invalidGapsScene.frames[0].normal_n))).toBeCloseTo(-1, 6);

    const zeroArrows = buildMacKenzieArrowSpecs(invalidGapsScene.frames[4], { scaleMPerN: 0.002, maxLengthM: 0.5 });
    expect(zeroArrows[2]).toMatchObject({ state: 'zero', lengthM: 0 });

    const invalidArrows = buildMacKenzieArrowSpecs(invalidGapsScene.frames[2], { scaleMPerN: 0.002, maxLengthM: 0.5 });
    expect(invalidArrows.every((a) => a.state === 'invalid' && a.lengthM === 0)).toBe(true);
  });
});

describe('formatIspReadout & IspDynamicScene', () => {
  it('renders synchronized valid readouts, ribbon meshes, and hub arrows', () => {
    expect(formatIspReadout(invalidGapsScene.frames[0], 0.05)).toMatchObject({ status: 'valid', f_n: '-12.0' });
    const { container } = render(<IspDynamicScene scene={invalidGapsScene} frameIndex={0} maxGapS={0.05} />);
    expect(screen.getByTestId('isp-canvas-mock')).toBeInTheDocument();
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('valid');
    expect(screen.getByTestId('isp-readout-panel')).toHaveTextContent('-12.0');
    expect(container.querySelectorAll('[data-isp-ribbon-segment]')).toHaveLength(2);
    expect(container.querySelectorAll('[data-isp-arrow]')).toHaveLength(3);
  });

  it('displays invalid_gap status for invalid frames, dt gaps, or null scene', () => {
    expect(formatIspReadout(invalidGapsScene.frames[2], 0.05).status).toBe('invalid_gap');
    expect(formatIspReadout(invalidGapsScene.frames[4], 0.05, invalidGapsScene.frames[1]).status).toBe('invalid_gap');
    render(<IspDynamicScene scene={invalidGapsScene} frameIndex={2} maxGapS={0.05} />);
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('invalid_gap');
    expect(screen.getByTestId('isp-readout-panel')).toHaveTextContent('low_tip_speed');
  });
});
