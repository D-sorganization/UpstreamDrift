import { cleanup, fireEvent, render, screen } from '@testing-library/react';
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
    expect(delta.textContent).toBe('+0.0 deg');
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

  it('P2-2: fails closed with fixture-refusal on empty frames array', () => {
    render(<ComparisonReplayViewer fixture={{ ...SAMPLE_FIXTURE, frames: [] }} />);

    expect(screen.getByTestId('fixture-refusal')).toBeInTheDocument();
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
      [...componentSource.matchAll(/(?:text|bg|border|stroke)-token-([a-z]+)/g)].map((m) => m[1]),
    );

    expect(usedTokens.size).toBeGreaterThan(0);
    expect([...usedTokens].filter((token) => !definedTokens.has(token))).toEqual([]);
  });

  it('draws each run skeleton with a theme-token stroke, not a hard-coded colour', () => {
    render(<ComparisonReplayViewer fixture={SAMPLE_FIXTURE} />);
    const polylines = document.querySelectorAll('polyline');
    expect(polylines).toHaveLength(2);
    for (const polyline of polylines) {
      expect(polyline.getAttribute('stroke')).toBeNull();
    }
    expect(polylines[0].getAttribute('class')).toContain('stroke-token-info');
    expect(polylines[1].getAttribute('class')).toContain('stroke-token-warning');
  });

  it('gives the skeleton SVG an accessible name', () => {
    render(<ComparisonReplayViewer fixture={SAMPLE_FIXTURE} />);
    const svg = screen.getByTestId('comparison-skeleton-svg');
    expect(svg.getAttribute('role')).toBe('img');
    const labelId = svg.getAttribute('aria-labelledby');
    expect(labelId).toBeTruthy();
    const title = labelId ? document.getElementById(labelId) : null;
    expect(title?.textContent ?? '').toMatch(/skeleton/i);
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

  const makeValidFixture = (): ComparisonReplayFixture =>
    structuredClone(SAMPLE_FIXTURE) as ComparisonReplayFixture;

  it('P0-1: renders fixture-refusal instead of throwing when frames or trunkAngleDeg is null', () => {
    const nullFrames = { ...makeValidFixture(), frames: null as unknown as ComparisonReplayFixture['frames'] };
    expect(() => render(<ComparisonReplayViewer fixture={nullFrames} />)).not.toThrow();
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
    cleanup();

    const badAngles = makeValidFixture();
    badAngles.frames[0] = {
      ...badAngles.frames[0],
      trunkAngleDeg: null as unknown as [number, number],
    };
    expect(() => render(<ComparisonReplayViewer fixture={badAngles} />)).not.toThrow();
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
  });

  it('P0-2: rejects non-array frames, null provenance, wrong-length tuples, and array-like points', () => {
    const cases: unknown[] = [
      { ...makeValidFixture(), frames: {} },
      { ...makeValidFixture(), provenance: null },
      null,
      { ...makeValidFixture(), runs: null },
      { ...makeValidFixture(), events: null },
      (() => {
        const fx = makeValidFixture();
        fx.frames[0].trunkAngleDeg = [10, 20, 99] as unknown as [number, number];
        return fx;
      })(),
      (() => {
        const fx = makeValidFixture();
        fx.frames[0].skeletons2d = null as unknown as ComparisonReplayFixture['frames'][number]['skeletons2d'];
        return fx;
      })(),
      (() => {
        const fx = makeValidFixture();
        fx.frames[0].skeletons2d[0][0] = { length: 2, 0: 0, 1: 0 } as unknown as [number, number];
        return fx;
      })(),
      (() => {
        const fx = makeValidFixture();
        fx.frames[0] = null as unknown as ComparisonReplayFixture['frames'][number];
        return fx;
      })(),
    ];
    for (const fx of cases) {
      expect(() => render(<ComparisonReplayViewer fixture={fx as ComparisonReplayFixture} />)).not.toThrow();
      expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
      cleanup();
    }
  });

  it('P1-1: rejects bool/blank/whitespace-duplicate run ids, __proto__, and blank version/provenance', () => {
    const cases: unknown[] = [
      { ...makeValidFixture(), version: '   ' },
      { ...makeValidFixture(), version: 1 },
      { ...makeValidFixture(), provenance: { sourceRepo: '', upstreamCommit: 'abc', allowlisted: true } },
      { ...makeValidFixture(), provenance: { sourceRepo: 'repo', upstreamCommit: '   ', allowlisted: true } },
      {
        ...makeValidFixture(),
        runs: [
          { id: true as unknown as string, label: 'A' },
          { id: false as unknown as string, label: 'B' },
        ],
      },
      {
        ...makeValidFixture(),
        runs: [
          { id: 'run-1', label: 'A' },
          { id: ' run-1 ', label: 'B' },
        ],
      },
      {
        ...makeValidFixture(),
        runs: [
          { id: '__proto__', label: 'A' },
          { id: 'run-2', label: 'B' },
        ],
      },
      {
        ...makeValidFixture(),
        runs: [
          { id: 'run-1', label: '  ' },
          { id: 'run-2', label: 'B' },
        ],
      },
      { ...makeValidFixture(), runs: [null, { id: 'run-2', label: 'B' }] },
    ];
    for (const fx of cases) {
      expect(() => render(<ComparisonReplayViewer fixture={fx as ComparisonReplayFixture} />)).not.toThrow();
      expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
      cleanup();
    }
  });

  it('P1-2: rejects non-monotonic or duplicate frame timestamps and inverted/out-of-range events', () => {
    const nonMono = makeValidFixture();
    nonMono.frames[0].tS = 0.5;
    nonMono.frames[1].tS = 0.2;
    render(<ComparisonReplayViewer fixture={nonMono} />);
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
    cleanup();

    const duplicate = makeValidFixture();
    duplicate.frames[1].tS = duplicate.frames[0].tS;
    render(<ComparisonReplayViewer fixture={duplicate} />);
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
    cleanup();

    const negative = makeValidFixture();
    negative.frames[0].tS = -0.1;
    render(<ComparisonReplayViewer fixture={negative} />);
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
    cleanup();

    const inverted = { ...makeValidFixture(), events: { topOfSwingS: 0.8, impactS: 0.2 } };
    render(<ComparisonReplayViewer fixture={inverted} />);
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
    cleanup();

    const outOfRange = { ...makeValidFixture(), events: { topOfSwingS: 0.15, impactS: 9999 } };
    render(<ComparisonReplayViewer fixture={outOfRange} />);
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
  });

  it('P1-3: normalizes -0.0 to +0.0 deg in delta readout', () => {
    const fx = makeValidFixture();
    fx.frames[0].trunkAngleDeg = [10.04, 10.0];
    render(<ComparisonReplayViewer fixture={fx} />);
    expect(screen.queryByText(/-0\.0 deg/)).toBeNull();
    expect(screen.getByText(/\+0\.0 deg/)).toBeTruthy();
    cleanup();

    const fx2 = makeValidFixture();
    fx2.frames[0].trunkAngleDeg = [10.001, 10.0];
    render(<ComparisonReplayViewer fixture={fx2} />);
    const payload = openPayload();
    expect(Object.is(payload.deltaDeg, -0)).toBe(false);
    expect(payload.deltaDeg).toBe(0);
  });

  it('P1-4: resets frameIndex and selectedEvent when fixture changes', () => {
    const fxA = makeValidFixture();
    const { rerender } = render(<ComparisonReplayViewer fixture={fxA} />);
    fireEvent.click(screen.getByRole('button', { name: /impact/i }));
    expect(Number((screen.getByRole('slider') as HTMLInputElement).value)).toBe(2);

    const fxB = {
      ...makeValidFixture(),
      version: '1.0-b',
      runs: [
        { id: 'run-c', label: 'C' },
        { id: 'run-d', label: 'D' },
      ] as [ComparisonReplayFixture['runs'][number], ComparisonReplayFixture['runs'][number]],
    };
    rerender(<ComparisonReplayViewer fixture={fxB} />);
    const slider = screen.getByRole('slider') as HTMLInputElement;
    expect(Number(slider.value)).toBe(0);
    const payload = openPayload();
    expect(payload.event).toBe('scrub');
  });

  it('P2-1: avoids -0.0 and NaN in rendered SVG polyline coordinates', () => {
    const fx = makeValidFixture();
    fx.frames[0].skeletons2d[0] = [
      [-1.2505, 1.4005],
      [0, 0],
    ];
    const { container } = render(<ComparisonReplayViewer fixture={fx} />);
    const points = container.querySelector('polyline')?.getAttribute('points') ?? '';
    expect(points).not.toContain('-0.0');
    expect(points).not.toContain('NaN');
  });

  it('refuses finite trunk angles whose delta overflows instead of throwing', () => {
    const fx = makeValidFixture();
    fx.frames[0].trunkAngleDeg = [-1e308, 1e308];
    expect(() => render(<ComparisonReplayViewer fixture={fx} />)).not.toThrow();
    expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
  });

  it('rejects booleans and numeric strings where a number is expected', () => {
    const cases: Array<(fx: ComparisonReplayFixture) => void> = [
      (fx) => {
        fx.frames[0].tS = true as unknown as number;
      },
      (fx) => {
        fx.frames[0].tS = '0.1' as unknown as number;
      },
      (fx) => {
        fx.frames[0].trunkAngleDeg = [true as unknown as number, 20];
      },
      (fx) => {
        fx.events.impactS = false as unknown as number;
      },
      (fx) => {
        fx.events.topOfSwingS = '0.15' as unknown as number;
      },
      (fx) => {
        fx.frames[0].skeletons2d[0][0] = [true as unknown as number, 0];
      },
    ];
    for (const mutate of cases) {
      const fx = makeValidFixture();
      mutate(fx);
      expect(() => render(<ComparisonReplayViewer fixture={fx} />)).not.toThrow();
      expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
      cleanup();
    }
  });

  it('refuses skeleton coordinates whose projection formats exponentially', () => {
    // A finite projection at >= 1e21 formats via toFixed as "8e+21", not a
    // decimal coordinate; SVG consumers are not required to parse that in a
    // points list, so the polyline would silently vanish (same class as the
    // overflow refusal below, at a smaller magnitude).
    for (const point of [
      [1e20, 0],
      [0, 1e20],
      [-1e20, 0],
    ] as Array<[number, number]>) {
      const fx = makeValidFixture();
      fx.frames[0].skeletons2d[0][0] = point;
      expectRefusal(fx, /frames\[0\]\.skeletons2d\[0\]\[0\] must project to finite coordinates/);
      cleanup();
    }
  });

  it('sends only the typed provenance fields in the handoff payload', () => {
    const fx = makeValidFixture();
    (fx.provenance as unknown as Record<string, unknown>).extraNote = 'do-not-send';
    render(<ComparisonReplayViewer fixture={fx} />);
    const payload = openPayload();
    expect(payload.provenance).toEqual(SAMPLE_FIXTURE.provenance);
    expect(screen.getByTestId('claude-handoff-payload').textContent).not.toContain('do-not-send');
  });

  it('scopes DOM ids per instance so two viewers keep their own title and label', () => {
    render(
      <>
        <ComparisonReplayViewer fixture={SAMPLE_FIXTURE} />
        <ComparisonReplayViewer fixture={SAMPLE_FIXTURE} />
      </>,
    );

    const svgs = screen.getAllByTestId('comparison-skeleton-svg');
    expect(svgs).toHaveLength(2);
    const labelIds = svgs.map((svg) => svg.getAttribute('aria-labelledby') ?? '');
    expect(labelIds[0]).not.toBe('');
    expect(labelIds[0]).not.toBe(labelIds[1]);
    // Each accessible name must resolve to a <title> inside its own SVG, not
    // the first viewer's title via a duplicated element id.
    svgs.forEach((svg, i) => {
      expect(svg.querySelector('title')?.id).toBe(labelIds[i]);
    });

    const sliders = screen.getAllByRole('slider') as HTMLInputElement[];
    expect(sliders[0].id).not.toBe('');
    expect(sliders[0].id).not.toBe(sliders[1].id);
    sliders.forEach((slider) => {
      const label = document.querySelector(`label[for="${slider.id}"]`);
      expect(label?.textContent).toMatch(/^t = /);
    });
  });

  it('refuses skeleton coordinates that overflow the SVG projection', () => {
    for (const point of [
      [1e308, 0],
      [0, 1e308],
    ] as Array<[number, number]>) {
      const fx = makeValidFixture();
      fx.frames[0].skeletons2d[0][0] = point;
      render(<ComparisonReplayViewer fixture={fx} />);
      expect(screen.getByTestId('fixture-refusal')).toBeTruthy();
      cleanup();
    }
  });
});
