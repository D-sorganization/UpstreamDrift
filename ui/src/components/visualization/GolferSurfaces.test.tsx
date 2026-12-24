import { render } from '@testing-library/react';
import type { ReactNode } from 'react';
import { describe, expect, it, vi } from 'vitest';

import { GolferModel } from './GolferModel';

vi.mock('@react-three/fiber', () => ({ useFrame: vi.fn() }));
vi.mock('@react-three/drei', () => ({ Line: () => null }));
vi.mock('./BallModel', () => ({ BallModel: () => null }));
vi.mock('./ClubHead', () => ({
  ClubHead: ({ name, material }: { name: string; material: ReactNode }) => (
    <mesh name={name}>{material}</mesh>
  ),
}));
vi.mock('@/avatar/Surface', () => ({
  Surface: ({ kind }: { kind: string }) => <span data-kind={kind} />,
}));

describe('golfer surface finishes (#15829)', () => {
  it.each([
    ['torso', 'polo'],
    ['left_arm', 'polo'],
    ['right_arm', 'polo'],
    ['left_leg', 'trousers'],
    ['right_leg', 'trousers'],
    ['club_shaft', 'carbon'],
    ['club_head', 'titanium'],
    ['head_skull', 'skin'],
  ])('shades %s as %s', (part, kind) => {
    const { container } = render(<GolferModel frame={null} />);
    const surface = container.querySelector(`[name="${part}"] > [data-kind]`);
    expect(surface?.getAttribute('data-kind')).toBe(kind);
  });
});
