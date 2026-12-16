import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import {
  ComparisonReplayViewer,
  type ComparisonReplayFixture,
} from './ComparisonReplayViewer';

const SAMPLE_FIXTURE: ComparisonReplayFixture = {
  version: '1.0.0',
  provenance: {
    sourceRepo: 'D-sorganization/UpstreamDrift',
    upstreamCommit: 'c88a312a00000000000000000000000000000000',
    allowlisted: true,
  },
  runs: [
    { id: 'coupled', label: 'Coupled Trunk' },
    { id: 'free', label: 'Free Trunk' },
  ],
  events: {
    topOfSwingS: 0.15,
    impactS: 0.3,
  },
  frames: [
    {
      tS: 0.0,
      trunkAngleDeg: [12.0, 12.0],
      skeletons2d: [
        [
          [0, 0],
          [0, 1],
        ],
        [
          [0, 0],
          [0.05, 1],
        ],
      ],
    },
    {
      tS: 0.15,
      trunkAngleDeg: [34.5, 38.0],
      skeletons2d: [
        [
          [0, 0],
          [-0.2, 0.95],
        ],
        [
          [0, 0],
          [-0.28, 0.92],
        ],
      ],
    },
    {
      tS: 0.3,
      trunkAngleDeg: [22.0, 31.5],
      skeletons2d: [
        [
          [0, 0],
          [0.18, 0.96],
        ],
        [
          [0, 0],
          [0.32, 0.91],
        ],
      ],
    },
  ],
};

describe('ComparisonReplayViewer (#15800)', () => {
  it('renders both runs, 2D skeleton SVG, and jumps to Impact on marker click', () => {
    render(<ComparisonReplayViewer fixture={SAMPLE_FIXTURE} />);

    expect(screen.getByText('Coupled Trunk')).toBeInTheDocument();
    expect(screen.getByText('Free Trunk')).toBeInTheDocument();
    expect(screen.getByTestId('comparison-skeleton-svg')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Impact/i }));
    expect(screen.getByTestId('frame-delta-deg')).toHaveTextContent('+9.5 deg');
  });

  it('reveals exact frame angles, delta, event, and provenance on Ask Claude click', () => {
    render(<ComparisonReplayViewer fixture={SAMPLE_FIXTURE} />);

    fireEvent.click(screen.getByRole('button', { name: /Top of Swing/i }));
    fireEvent.click(
      screen.getByRole('button', { name: /Ask Claude about this frame/i }),
    );

    const payload = screen.getByTestId('claude-handoff-payload');
    expect(payload).toHaveTextContent('topOfSwing');
    expect(payload).toHaveTextContent('34.5');
    expect(payload).toHaveTextContent('38');
    expect(payload).toHaveTextContent('D-sorganization/UpstreamDrift');
  });
});
