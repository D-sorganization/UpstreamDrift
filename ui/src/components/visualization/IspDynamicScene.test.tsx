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
  DEFAULT_MAX_GAP_S,
  NOMINAL_CAPTURE_HZ,
  buildDynamicRibbonSegments,
  formatIspReadout,
  ispFrameDisplayable,
  ispFrameHasTimeGap,
  ispFrameUsable,
  ispRenderableArrows,
  ispScenePayloadUsable,
  vec3ToThreeYUp,
  type ArrowGlyph,
  type IspDynamicSceneData,
} from './ispDynamicGeometry';
import { IspDynamicScene } from './IspDynamicScene';

const invalidGapsScene = fixtures.invalidGaps as unknown as IspDynamicSceneData;
const twistScene = fixtures.fixedShaftHubTwist as unknown as IspDynamicSceneData;
const zeroAxisScene = fixtures.zeroAxisDegenerate as unknown as IspDynamicSceneData;

function unitYUpDelta(glyph: ArrowGlyph): [number, number, number] {
  const delta = vec3ToThreeYUp(glyph.tip_m).sub(vec3ToThreeYUp(glyph.tail_m)).normalize();
  return [delta.x, delta.y, delta.z].map((v) => Math.round(v * 1e6) / 1e6) as [number, number, number];
}

describe('vec3ToThreeYUp', () => {
  it('applies right-handed Z-up (x, y, z) to Y-up (x, z, -y)', () => {
    const v = vec3ToThreeYUp([1, 2, 3]);
    expect([v.x, v.y, v.z]).toEqual([1, 3, -2]);
  });
});

describe('registered capture cadence', () => {
  it('derives the gap tolerance from the nominal 30 Hz capture cadence', () => {
    expect(NOMINAL_CAPTURE_HZ).toBe(30);
    expect(DEFAULT_MAX_GAP_S).toBeCloseTo(2 / 30, 12);
  });
});

describe('single frame-validity criterion', () => {
  it('rejects a valid-flagged frame whose axis is the zero vector', () => {
    expect(zeroAxisScene.frames[1].valid).toBe(true);
    expect(ispFrameUsable(zeroAxisScene.frames[1])).toBe(false);
    expect(ispFrameUsable(zeroAxisScene.frames[0])).toBe(true);
    expect(ispFrameUsable(invalidGapsScene.frames[2])).toBe(false);
  });

  it('ribbon, arrows, and HUD apply the same criterion', () => {
    const segs = buildDynamicRibbonSegments(zeroAxisScene.frames, { maxGapS: 0.05, halfWidthM: 0.05 });
    expect(segs.map((s) => s.frameIndices)).toEqual([[0], [2]]);
    expect(ispRenderableArrows(zeroAxisScene.frames[1])).toHaveLength(0);
    expect(formatIspReadout(zeroAxisScene.frames[1], 0.05).status).toBe('degenerate');
  });

  it('scene fabricates no ribbon or arrow for the degenerate active frame', () => {
    const { container } = render(<IspDynamicScene scene={zeroAxisScene} frameIndex={1} maxGapS={0.05} />);
    expect(container.querySelectorAll('[data-isp-arrow]')).toHaveLength(0);
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('degenerate');
  });

  it('suppresses 3D arrows and HUD forces identically when two valid frames cross DEFAULT_MAX_GAP_S', () => {
    const f0 = invalidGapsScene.frames[0];
    const f1 = { ...f0, t_s: f0.t_s + 0.1 }; // 0.1 s > DEFAULT_MAX_GAP_S (2/30 s)
    expect(ispFrameUsable(f0)).toBe(true);
    expect(ispFrameUsable(f1)).toBe(true);
    expect(f1.arrows?.length).toBe(3);
    expect(ispFrameHasTimeGap(f1, f0, DEFAULT_MAX_GAP_S)).toBe(true);
    expect(ispFrameDisplayable(f1, f0, DEFAULT_MAX_GAP_S)).toBe(false);

    const gappedScene: IspDynamicSceneData = { ...invalidGapsScene, frames: [f0, f1] };
    const readout = formatIspReadout(f1, DEFAULT_MAX_GAP_S, f0);
    expect(readout.status).toBe('invalid_gap');
    expect(readout.arrowCount).toBe(0);
    expect(readout.f_s).toBe('--');

    const { container } = render(<IspDynamicScene scene={gappedScene} frameIndex={1} />);
    expect(container.querySelectorAll('[data-isp-arrow]')).toHaveLength(readout.arrowCount);
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('invalid_gap');
    expect(screen.queryByTestId('isp-arrow-legend')).toBeNull();
  });

  it('suppresses 3D arrows and HUD forces identically for a usable frame flagged with time_gap', () => {
    const flagged = { ...invalidGapsScene.frames[0], degeneracy_flags: ['time_gap'] };
    expect(ispFrameUsable(flagged)).toBe(true);
    expect(flagged.arrows?.length).toBe(3);
    expect(ispFrameDisplayable(flagged)).toBe(false);

    const flaggedScene: IspDynamicSceneData = { ...invalidGapsScene, frames: [flagged] };
    const readout = formatIspReadout(flagged);
    expect(readout.status).toBe('invalid_gap');
    expect(readout.arrowCount).toBe(0);

    const { container } = render(<IspDynamicScene scene={flaggedScene} frameIndex={0} />);
    expect(container.querySelectorAll('[data-isp-arrow]')).toHaveLength(readout.arrowCount);
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('invalid_gap');
    expect(screen.queryByTestId('isp-arrow-legend')).toBeNull();
  });
});

describe('payload-serialized MacKenzie arrows (ADR-0052)', () => {
  it('renders the glyph set as received, with the clamped glyph flagged and counted', () => {
    const arrows = ispRenderableArrows(invalidGapsScene.frames[0]);
    expect(arrows.map((g) => g.label)).toEqual(['F_s', 'F_t', 'F_n']);
    expect(arrows.map((g) => g.clamped)).toEqual([true, false, false]);
    const readout = formatIspReadout(invalidGapsScene.frames[0], 0.05);
    expect(readout.arrowCount).toBe(3);
    expect(readout.clampedCount).toBe(1);
    const { container } = render(<IspDynamicScene scene={invalidGapsScene} frameIndex={0} maxGapS={0.05} />);
    expect(container.querySelectorAll('[data-isp-arrow]')).toHaveLength(3);
    expect(container.querySelectorAll('[data-arrow-state="clamped"]')).toHaveLength(1);
    expect(screen.getByTestId('isp-readout-panel')).toHaveTextContent('clamped: 1');
  });

  it('glyph directions follow their axes under the Y-up mapping, asserted with literals', () => {
    const arrows = ispRenderableArrows(invalidGapsScene.frames[0]);
    expect(unitYUpDelta(arrows[0])).toEqual([-0.258819, -0.965926, 0]);
    expect(unitYUpDelta(arrows[1])).toEqual([0.965926, -0.258819, 0]);
    expect(unitYUpDelta(arrows[2])).toEqual([0, 0, -1]);
  });

  it('a zero force simply has no glyph, never a fabricated placeholder', () => {
    const arrows = ispRenderableArrows(invalidGapsScene.frames[4]);
    expect(arrows.map((g) => g.label)).toEqual(['F_s', 'F_t']);
  });

  it('an invalid frame renders no arrows', () => {
    expect(invalidGapsScene.frames[2].arrows).toEqual([]);
    expect(ispRenderableArrows(invalidGapsScene.frames[2])).toHaveLength(0);
  });
});

describe('payload units/frame guard', () => {
  it('refuses scenes that misdeclare coordinate frame, units, or sign convention', () => {
    expect(ispScenePayloadUsable(invalidGapsScene)).toBe(true);
    expect(ispScenePayloadUsable({ ...invalidGapsScene, coordinate_frame: 'world_y_up' })).toBe(false);
    expect(ispScenePayloadUsable({ ...invalidGapsScene, units: { ...invalidGapsScene.units, force: 'kgf' } })).toBe(false);
    expect(ispScenePayloadUsable({ ...invalidGapsScene, sign_convention: 'compression-positive' })).toBe(false);
    expect(ispScenePayloadUsable(null)).toBe(false);
  });

  it('a mislabelled payload renders nothing instead of silently mis-plotting', () => {
    const bad = { ...invalidGapsScene, coordinate_frame: 'world_y_up' };
    const { container } = render(<IspDynamicScene scene={bad} frameIndex={0} maxGapS={0.05} />);
    expect(container.querySelectorAll('[data-isp-ribbon-segment]')).toHaveLength(0);
    expect(container.querySelectorAll('[data-isp-arrow]')).toHaveLength(0);
  });
});

describe('buildDynamicRibbonSegments', () => {
  it('splits ribbon strips cleanly across invalid frames and single-frame runs', () => {
    const segments = buildDynamicRibbonSegments(invalidGapsScene.frames, { maxGapS: 0.05, halfWidthM: 0.05 });
    expect(segments).toHaveLength(2);
    expect(segments.map((s) => s.frameIndices)).toEqual([[0, 1], [4, 5]]);
    for (const seg of segments) {
      expect((seg.geometry.getAttribute('position') as THREE.BufferAttribute).count).toBe(4);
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

describe('formatIspReadout & IspDynamicScene', () => {
  it('renders synchronized valid readouts, ribbon meshes, and payload arrows', () => {
    expect(formatIspReadout(invalidGapsScene.frames[0], 0.05)).toMatchObject({ status: 'valid', f_n: '-12.0' });
    const { container } = render(<IspDynamicScene scene={invalidGapsScene} frameIndex={0} maxGapS={0.05} />);
    expect(screen.getByTestId('isp-canvas-mock')).toBeInTheDocument();
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('valid');
    expect(screen.getByTestId('isp-readout-panel')).toHaveTextContent('-12.0');
    expect(container.querySelectorAll('[data-isp-ribbon-segment]')).toHaveLength(2);
    expect(container.querySelectorAll('[data-isp-arrow]')).toHaveLength(3);
  });

  it('separates degeneracy status from time gaps', () => {
    expect(formatIspReadout(invalidGapsScene.frames[2], 0.05).status).toBe('degenerate');
    expect(formatIspReadout(invalidGapsScene.frames[4], 0.05, invalidGapsScene.frames[1]).status).toBe('invalid_gap');
    render(<IspDynamicScene scene={invalidGapsScene} frameIndex={2} maxGapS={0.05} />);
    expect(screen.getByTestId('isp-status-badge')).toHaveTextContent('degenerate');
    expect(screen.getByTestId('isp-readout-panel')).toHaveTextContent('low_tip_speed');
  });
});
