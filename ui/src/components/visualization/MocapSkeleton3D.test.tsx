/**
 * Tests for MocapSkeleton3D component.
 *
 * See issue #8406
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from '@testing-library/react';
import { screen } from '@testing-library/dom';

// Mock react-three/fiber before importing the component
vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children, ...props }: { children: React.ReactNode; [key: string]: unknown }) => (
    <div data-testid="canvas-mock" {...props}>{children}</div>
  ),
  useFrame: vi.fn(),
}));

// Mock react-three/drei
vi.mock('@react-three/drei', () => ({
  OrbitControls: () => <div data-testid="orbit-controls-mock" />,
  Grid: () => <div data-testid="grid-mock" />,
  Line: ({ points }: { points: number[][] }) => (
    <div data-testid="bone-line-mock" data-points={points?.length || 0} />
  ),
}));

import { OrbitReady } from '@/components/viewers/camera/viewpoint';
import { MocapSkeleton3D } from './MocapSkeleton3D';
import type { MocapJoint } from './MocapSkeleton3D';

const SAMPLE_JOINTS: MocapJoint[] = [
  { name: 'hips', position: [0, 0.9, 0.1], confidence: 0.95, parent: null },
  { name: 'spine', position: [0, 1.2, 0.1], confidence: 0.9, parent: 'hips' },
  { name: 'head', position: [0, 1.6, 0.12], confidence: 0.85, parent: 'spine' },
  {
    name: 'left_shoulder',
    position: [-0.2, 1.4, 0.1],
    confidence: 0.8,
    parent: 'spine',
  },
];

describe('MocapSkeleton3D', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders the Canvas with orbit controls and grid', () => {
    render(<MocapSkeleton3D joints={SAMPLE_JOINTS} />);

    expect(screen.getByTestId('mocap-skeleton-3d')).toBeInTheDocument();
    expect(screen.getByTestId('canvas-mock')).toBeInTheDocument();
    expect(screen.getByTestId('orbit-controls-mock')).toBeInTheDocument();
    expect(screen.getByTestId('grid-mock')).toBeInTheDocument();
  });

  it('uses demand rendering for replay and preserves live capture defaults', () => {
    const { rerender } = render(<MocapSkeleton3D joints={SAMPLE_JOINTS} />);
    expect(screen.getByTestId('canvas-mock')).toHaveAttribute('frameloop', 'always');
    rerender(
      <OrbitReady value={vi.fn()}>
        <MocapSkeleton3D joints={SAMPLE_JOINTS} />
      </OrbitReady>,
    );
    expect(screen.getByTestId('canvas-mock')).toHaveAttribute('frameloop', 'demand');
  });

  it('renders one sphere mesh per joint', () => {
    const { container } = render(<MocapSkeleton3D joints={SAMPLE_JOINTS} />);

    // <mesh> elements come out of the mocked Canvas as literal DOM tags.
    const meshes = container.querySelectorAll('mesh');
    expect(meshes).toHaveLength(SAMPLE_JOINTS.length);
  });

  it('renders one bone segment per parented joint', () => {
    render(<MocapSkeleton3D joints={SAMPLE_JOINTS} />);

    // 3 joints have a parent -> 3 bones, each a 2-point line
    const bones = screen.getAllByTestId('bone-line-mock');
    expect(bones).toHaveLength(3);
    for (const bone of bones) {
      expect(bone).toHaveAttribute('data-points', '2');
    }
  });

  it('skips bones whose parent joint is missing from the frame', () => {
    const joints: MocapJoint[] = [
      { name: 'hand', position: [0, 1, 0], confidence: 1, parent: 'wrist' },
    ];
    render(<MocapSkeleton3D joints={joints} />);

    expect(screen.queryByTestId('bone-line-mock')).toBeNull();
  });

  it('renders an empty scene without crashing when no joints are given', () => {
    const { container } = render(<MocapSkeleton3D joints={[]} />);

    expect(screen.getByTestId('mocap-skeleton-3d')).toBeInTheDocument();
    expect(container.querySelectorAll('mesh')).toHaveLength(0);
  });

  it('treats missing z components as zero', () => {
    const joints: MocapJoint[] = [
      { name: 'a', position: [0.1, 0.2], confidence: 1, parent: null },
      { name: 'b', position: [0.2, 0.4], confidence: 1, parent: 'a' },
    ];
    const { container } = render(<MocapSkeleton3D joints={joints} />);

    expect(container.querySelectorAll('mesh')).toHaveLength(2);
    expect(screen.getAllByTestId('bone-line-mock')).toHaveLength(1);
  });
});

it('applies the selected scale and dimming to the rendered joints without changing their positions', async () => {
  const { appearance, DEFAULT_MARKERS } = await import('./markerStyle');
  const look = appearance(SAMPLE_JOINTS, { ...DEFAULT_MARKERS, focus: 'left_shoulder', size: 0.4, grid: false });
  const view = render(<MocapSkeleton3D joints={SAMPLE_JOINTS} look={look} />);
  expect(screen.queryByTestId('grid-mock')).toBeNull();
  const meshes = view.container.querySelectorAll('mesh');
  const shoulder = meshes[3];
  expect(Number(shoulder.getAttribute('scale'))).toBeCloseTo(0.04 * 0.4 * 1.6);
  expect(shoulder.getAttribute('position')).toBe(SAMPLE_JOINTS[3].position.join(','));
  expect(shoulder.querySelector('meshstandardmaterial')).toHaveAttribute('color', '#ffb84c');
  expect(Number(meshes[0].querySelector('meshstandardmaterial')?.getAttribute('opacity'))).toBeCloseTo((0.4 + 0.6 * SAMPLE_JOINTS[0].confidence) * 0.22, 6);
  view.rerender(<MocapSkeleton3D joints={SAMPLE_JOINTS} />);
  expect(screen.getByTestId('grid-mock')).toBeVisible();
  expect(Number(shoulder.getAttribute('scale'))).toBeCloseTo(0.04);
  expect(shoulder.getAttribute('position')).toBe(SAMPLE_JOINTS[3].position.join(','));
});

it('keeps zero-confidence placeholders and their edges out of the orbit view', () => {
  const {container} = render(<MocapSkeleton3D joints={SAMPLE_JOINTS.map(j=>j.name==='spine'? {...j,confidence:0}:j)}/>);
  expect(container.querySelectorAll('mesh')).toHaveLength(3);
  expect(screen.queryByTestId('bone-line-mock')).toBeNull();
});
