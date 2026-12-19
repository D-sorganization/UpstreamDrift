import { fireEvent, render, screen } from '@testing-library/react';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

import { ComparisonReplayViewer, type ComparisonReplayFixture } from './ComparisonReplayViewer';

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

const segment = (tipX: number): [Array<[number, number]>, Array<[number, number]>] => [
  [
    [0, 0],
    [tipX, 1],
  ],
  [
    [0, 0],
    [tipX + 0.05, 1],
  ],
];

// Event times sit between frames, as on sampled data (frame step 0.1 s).
const OFF_GRID_FIXTURE: ComparisonReplayFixture = {
  ...SAMPLE_FIXTURE,
  events: { topOfSwingS: 0.137, impactS: 0.268 },
  frames: [
    { tS: 0.0, trunkAngleDeg: [12.0, 12.0], skeletons2d: segment(0) },
    { tS: 0.1, trunkAngleDeg: [34.5, 38.0], skeletons2d: segment(-0.2) },
    { tS: 0.2, trunkAngleDeg: [30.0, 26.0], skeletons2d: segment(-0.1) },
    { tS: 0.3, trunkAngleDeg: [22.0, 31.5], skeletons2d: segment(0.18) },
    { tS: 0.4, trunkAngleDeg: [10.0, 9.96], skeletons2d: segment(0.3) },
  ],
};

function openPayload(): Record<string, unknown> {
  fireEvent.click(screen.getByRole('button', { name: /Ask Claude about this frame/i }));
  return JSON.parse(screen.getByTestId('claude-handoff-payload').textContent ?? '');
}

describe('ComparisonReplayViewer (#15800)', () => {
  it('renders both runs, 2D skeleton SVG, and jumps to Impact on marker click', () => {
    render(<ComparisonReplayViewer fixture={SAMPLE_FIXTURE} />);

    expect(screen.getByText('Coupled Trunk')).toBeInTheDocument();
    expect(screen.getByText('Free Trunk')).toBeInTheDocument();
    expect(screen.getByTestId('comparison-skeleton-svg')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Impact/i }));
    expect(screen.getByTestId('frame-delta-deg')).toHaveTextContent('+9.5 deg');
  });

  it('names the clicked event in the payload when event times are off the frame grid', () => {
    render(<ComparisonReplayViewer fixture={OFF_GRID_FIXTURE} />);

    fireEvent.click(screen.getByRole('button', { name: /^Impact$/i }));
    expect(openPayload()).toEqual({
      event: 'impact',
      eventTimeS: 0.268,
      timeS: 0.3,
      anglesDeg: { coupled: 22.0, free: 31.5 },
      deltaDeg: 9.5,
      provenance: SAMPLE_FIXTURE.provenance,
    });
  });

  it('labels Top of Swing off-grid, then reverts to scrub after the scrubber moves', () => {
    render(<ComparisonReplayViewer fixture={OFF_GRID_FIXTURE} />);

    fireEvent.click(screen.getByRole('button', { name: /Top of Swing/i }));
    const top = openPayload();
    expect(top.event).toBe('topOfSwing');
    expect(top.eventTimeS).toBe(0.137);
    expect(top.timeS).toBe(0.1);

    fireEvent.change(screen.getByRole('slider'), { target: { value: '2' } });
    const scrubbed = JSON.parse(screen.getByTestId('claude-handoff-payload').textContent ?? '');
    expect(scrubbed.event).toBe('scrub');
    expect(scrubbed.eventTimeS).toBeNull();
    expect(scrubbed.timeS).toBe(0.2);
  });

  it('scrubs frames and shows signed deltas, including negative and tiny negative', () => {
    render(<ComparisonReplayViewer fixture={OFF_GRID_FIXTURE} />);
    const slider = screen.getByRole('slider');
    const delta = screen.getByTestId('frame-delta-deg');

    expect(delta.textContent).toBe('+0.0 deg');
    fireEvent.change(slider, { target: { value: '2' } });
    expect(screen.getByText('t = 0.20s')).toBeInTheDocument();
    expect(delta.textContent).toBe('-4.0 deg');
    fireEvent.change(slider, { target: { value: '4' } });
    expect(delta.textContent).toBe('-0.0 deg');
    fireEvent.change(slider, { target: { value: '1' } });
    expect(delta.textContent).toBe('+3.5 deg');
  });

  it('keeps the payload hidden until the button is clicked and hides it again on toggle', () => {
    render(<ComparisonReplayViewer fixture={OFF_GRID_FIXTURE} />);
    const ask = screen.getByRole('button', {
      name: /Ask Claude about this frame/i,
    });

    expect(screen.queryByTestId('claude-handoff-payload')).toBeNull();
    fireEvent.click(ask);
    expect(screen.getByTestId('claude-handoff-payload')).toBeInTheDocument();
    fireEvent.click(ask);
    expect(screen.queryByTestId('claude-handoff-payload')).toBeNull();
  });

  it('renders the empty-frames fallback without a scrubber or payload control', () => {
    render(<ComparisonReplayViewer fixture={{ ...SAMPLE_FIXTURE, frames: [] }} />);

    expect(screen.getByText('No replay frames available.')).toBeInTheDocument();
    expect(screen.queryByRole('slider')).toBeNull();
    expect(screen.queryByRole('button', { name: /Ask Claude/i })).toBeNull();
  });

  const expectRefusal = (fixture: ComparisonReplayFixture, field: RegExp): void => {
    render(<ComparisonReplayViewer fixture={fixture} />);
    expect(screen.getByTestId('fixture-refusal')).toHaveTextContent(field);
    expect(screen.queryByTestId('comparison-skeleton-svg')).toBeNull();
    expect(screen.queryByRole('button', { name: /Ask Claude/i })).toBeNull();
  };

  it('refuses a fixture whose runs share an id', () => {
    expectRefusal(
      {
        ...SAMPLE_FIXTURE,
        runs: [
          { id: 'same', label: 'Run A' },
          { id: 'same', label: 'Run B' },
        ],
      },
      /runs.*duplicate run id.*same/i,
    );
  });

  it('refuses a fixture with a NaN trunk angle instead of rendering NaN deg', () => {
    const frames = SAMPLE_FIXTURE.frames.map((f, i) =>
      i === 1
        ? { ...f, trunkAngleDeg: [Number.NaN, f.trunkAngleDeg[1]] as [number, number] }
        : f,
    );
    expectRefusal({ ...SAMPLE_FIXTURE, frames }, /frames\[1\]\.trunkAngleDeg\[0\]/);
  });

  it('refuses a fixture with a non-finite frame time', () => {
    const frames = SAMPLE_FIXTURE.frames.map((f, i) =>
      i === 2 ? { ...f, tS: Number.POSITIVE_INFINITY } : f,
    );
    expectRefusal({ ...SAMPLE_FIXTURE, frames }, /frames\[2\]\.tS/);
  });

  it('refuses a fixture with a non-finite event time', () => {
    expectRefusal(
      { ...SAMPLE_FIXTURE, events: { topOfSwingS: 0.15, impactS: Number.NaN } },
      /events\.impactS/,
    );
  });

  const withSkeletonPoint = (
    frameIdx: number,
    run: 0 | 1,
    pointIdx: number,
    point: number[],
  ): ComparisonReplayFixture => ({
    ...SAMPLE_FIXTURE,
    frames: SAMPLE_FIXTURE.frames.map((f, i) => {
      if (i !== frameIdx) {
        return f;
      }
      const skeletons = f.skeletons2d.map((coords, r) =>
        r === run ? coords.map((c, j) => (j === pointIdx ? point : c)) : coords,
      ) as ComparisonReplayFixture['frames'][number]['skeletons2d'];
      return { ...f, skeletons2d: skeletons };
    }),
  });

  it.each([
    ['NaN x in run A', 0, 0, 0, [Number.NaN, 0], /frames\[0\]\.skeletons2d\[0\]\[0\]/],
    ['Infinity y in run B', 1, 1, 1, [0, Number.POSITIVE_INFINITY], /frames\[1\]\.skeletons2d\[1\]\[1\]/],
    ['-Infinity x in run A', 2, 0, 1, [Number.NEGATIVE_INFINITY, 0], /frames\[2\]\.skeletons2d\[0\]\[1\]/],
    ['a one-coordinate point', 0, 1, 0, [0], /frames\[0\]\.skeletons2d\[1\]\[0\]/],
  ] as const)(
    'refuses a fixture with %s instead of drawing a broken polyline',
    (_name, frameIdx, run, pointIdx, point, field) => {
      expectRefusal(withSkeletonPoint(frameIdx, run, pointIdx, [...point]), field);
    },
  );

  const withSkeletons = (frameIdx: number, skeletons: unknown): ComparisonReplayFixture => ({
    ...SAMPLE_FIXTURE,
    frames: SAMPLE_FIXTURE.frames.map((f, i) =>
      i === frameIdx
        ? {
            ...f,
            skeletons2d: skeletons as ComparisonReplayFixture['frames'][number]['skeletons2d'],
          }
        : f,
    ),
  });

  it.each([
    [
      'a missing run B point list',
      [[[0, 0], [0, 1]]],
      /frames\[1\]\.skeletons2d\[1\] must be a list of at least two points/,
    ],
    [
      'an empty run A point list',
      [[], [[0, 0], [0, 1]]],
      /frames\[1\]\.skeletons2d\[0\] must be a list of at least two points/,
    ],
    [
      'a one-point run B point list',
      [[[0, 0], [0, 1]], [[0, 0]]],
      /frames\[1\]\.skeletons2d\[1\] must be a list of at least two points/,
    ],
  ] as const)(
    'refuses a fixture with %s instead of silently dropping a polyline',
    (_name, skeletons, field) => {
      expectRefusal(withSkeletons(1, skeletons), field);
    },
  );

  it.each([
    ['a single run', [{ id: 'coupled', label: 'Coupled Trunk' }]],
    [
      'three runs',
      [
        { id: 'coupled', label: 'Coupled Trunk' },
        { id: 'free', label: 'Free Trunk' },
        { id: 'extra', label: 'Extra Trunk' },
      ],
    ],
  ] as const)(
    'refuses a fixture with %s instead of blanking on an undefined run',
    (_name, runs) => {
      expectRefusal(
        { ...SAMPLE_FIXTURE, runs: runs as unknown as ComparisonReplayFixture['runs'] },
        /runs: expected two runs/,
      );
    },
  );

  it('uses only token utilities the Tailwind theme defines', () => {
    // vitest runs with the ui/ directory as cwd; import.meta.url is an http URL
    // under the jsdom environment, so resolve the sources from disk instead.
    const uiRoot = process.cwd();
    const componentSource = readFileSync(
      path.join(uiRoot, 'src/components/analysis/ComparisonReplayViewer.tsx'),
      'utf8',
    );
    const tailwindSource = readFileSync(path.join(uiRoot, 'tailwind.config.js'), 'utf8');
    // The `token` colour map is the one theme block every `*-token-*` utility
    // must resolve against; an undefined key silently yields two identical
    // colours instead of a build error.
    const tokenBlock = /token:\s*\{([\s\S]*?)\}/.exec(tailwindSource)?.[1] ?? '';
    const definedTokens = new Set([...tokenBlock.matchAll(/(\w+):/g)].map((m) => m[1]));
    const usedTokens = new Set(
      [...componentSource.matchAll(/(?:text|bg|border)-token-([a-z]+)/g)].map((m) => m[1]),
    );

    expect(usedTokens.size).toBeGreaterThan(0);
    expect([...usedTokens].filter((token) => !definedTokens.has(token))).toEqual([]);
  });

  it('refuses a fixture that is not allowlisted', () => {
    expectRefusal(
      {
        ...SAMPLE_FIXTURE,
        provenance: { ...SAMPLE_FIXTURE.provenance, allowlisted: false },
      },
      /provenance\.allowlisted/,
    );
  });
});
