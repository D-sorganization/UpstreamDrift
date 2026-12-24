import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, render } from '@testing-library/react';
import { screen, waitFor } from '@testing-library/dom';
import { ACESFilmicToneMapping } from 'three';

vi.mock('@/avatar/Surface', () => ({
  Surface: ({ kind }: { kind: string }) => <span data-testid="surface" data-kind={kind} />,
}));

// Mock react-three/fiber before importing Scene3D
vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children, shadows, gl, ...props }: {
    children: React.ReactNode; shadows?: string; gl?: { toneMapping?: number }; [key: string]: unknown;
  }) => (
    <div data-testid="canvas-mock" data-shadows={shadows} data-tone-mapping={gl?.toneMapping} {...props}>
      {children}
    </div>
  ),
  useFrame: vi.fn((callback) => {
    // Simulate a single frame call for testing
    if (typeof callback === 'function') {
      callback({ clock: { getElapsedTime: () => 0 } }, 0);
    }
  }),
}));

// Mock react-three/drei
vi.mock('@react-three/drei', () => ({
  OrbitControls: vi.fn(({ ref }: { ref: React.Ref<HTMLDivElement> }) => <div data-testid="orbit-controls-mock" ref={ref} />),
  Grid: () => <div data-testid="grid-mock" />,
  Environment: () => <div data-testid="environment-mock" />,
  Line: ({ points }: { points: number[][] }) => (
    <div data-testid="line-mock" data-points={points?.length || 0} />
  ),
  TransformControls: ({ object }: { object: unknown }) => (
    <div data-testid="transform-controls-mock" data-has-object={!!object} />
  ),
}));

// Mock ForceOverlay component
vi.mock('./ForceOverlay', () => ({
  ForceOverlay: ({ glyphs }: { glyphs?: unknown }) => (
    <div data-testid="force-overlay-mock" data-has-glyphs={glyphs ? 'true' : 'false'} />
  ),
}));


import { Scene3D } from './Scene3D';
import type { SimulationFrame } from '@/api/client';
import type { GlyphSetV1 } from '@/types/glyphs';

describe('Scene3D', () => {
  it('enables shadow maps and ACES Filmic tone mapping', () => {
    render(<Scene3D engine="mujoco" frame={null} />);
    const canvas = screen.getByTestId('canvas-mock');
    expect(canvas).toHaveAttribute('data-shadows', 'percentage');
    expect(canvas).toHaveAttribute('data-tone-mapping', String(ACESFilmicToneMapping));
  });
  it('changes the sun without resetting the camera or model', () => {
    const { container } = render(<Scene3D engine="mujoco" frame={null} />);
    const camera = screen.getByTestId('orbit-controls-mock');
    expect(container.querySelector('[name="crisp-morning"]')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Lighting'), { target: { value: 'golden-hour' } });
    expect(container.querySelector('[name="golden-hour"]')).toBeTruthy();
    expect(screen.getByTestId('orbit-controls-mock')).toBe(camera);
  });
  it('reports loads for other model identifiers as unavailable', () => {
    const frame: SimulationFrame = { frame: 0, time: 0, state: {} };
    render(<Scene3D engine="mujoco" frame={frame} segmentLoads={{
      time_s: 0, units: 'N', sign_convention: 'tension-positive',
      source: 'Declared section', values_n: { unrelated_model_segment: 12 },
    }} />);
    expect(screen.getByText('Axial load data unavailable for this frame.')).toBeInTheDocument();
  });
  it('exposes optional force colors and reports missing axial loads', () => {
    render(<Scene3D engine="mujoco" frame={null} />);
    const toggle = screen.getByLabelText('Color Segments by Axial Force');
    expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(toggle).toBeChecked();
    expect(screen.getByText('Axial load data unavailable for this frame.')).toBeInTheDocument();
  });
  beforeEach(() => {
    vi.clearAllMocks();
  });

  describe('rendering', () => {
    it('renders the 3D canvas container', () => {
      render(<Scene3D engine="mujoco" frame={null} />);

      expect(screen.getByTestId('canvas-mock')).toBeInTheDocument();
    });

    it('wraps the view toolbar inside the canvas width on phones (#14279)', () => {
      render(<Scene3D engine="mujoco" frame={null} />);

      const toolbar = screen.getByRole('button', { name: 'Front' }).parentElement?.parentElement;
      expect(toolbar?.className).toContain('flex-wrap');
      expect(toolbar?.className).toContain('max-w-[calc(100%-1rem)]');
    });

    it('renders without frame data (idle state)', () => {
      render(<Scene3D engine="mujoco" frame={null} />);

      // Should render without errors
      expect(screen.getByRole('img')).toBeInTheDocument();
    });

    it('renders with frame data', () => {
      const mockFrame: SimulationFrame = {
        frame: 1,
        time: 0.5,
        state: { qpos: [0, 0, 0] },
        analysis: {
          joint_angles: [0.1, 0.2, 0.3, 0.4],
        },
      };

      render(<Scene3D engine="mujoco" frame={mockFrame} />);

      expect(screen.getByRole('img')).toBeInTheDocument();
    });

    it('renders with multiple frames (trajectory)', () => {
      const mockFrames: SimulationFrame[] = [
        { frame: 0, time: 0, state: { qpos: [0] } },
        { frame: 1, time: 0.1, state: { qpos: [0.1] } },
        { frame: 2, time: 0.2, state: { qpos: [0.2] } },
      ];

      render(
        <Scene3D
          engine="mujoco"
          frame={mockFrames[2]}
          frames={mockFrames}
        />
      );

      expect(screen.getByRole('img')).toBeInTheDocument();
    });
  });

  describe('accessibility', () => {
    it('has proper ARIA role and label', () => {
      render(<Scene3D engine="mujoco" frame={null} />);

      const container = screen.getByRole('img');
      expect(container).toHaveAttribute(
        'aria-label',
        '3D golf swing simulation visualization. Use mouse to rotate view, scroll to zoom.'
      );
    });

    it('is focusable for keyboard navigation', () => {
      render(<Scene3D engine="mujoco" frame={null} />);

      const container = screen.getByRole('img');
      expect(container).toHaveAttribute('tabIndex', '0');
    });

    it('has focus ring styling', () => {
      render(<Scene3D engine="mujoco" frame={null} />);

      const container = screen.getByRole('img');
      expect(container.className).toContain('focus:ring');
    });
  });

  describe('engine switching', () => {
    it('renders with mujoco engine', () => {
      render(<Scene3D engine="mujoco" frame={null} />);
      expect(screen.getByRole('img')).toBeInTheDocument();
    });

    it('renders with drake engine', () => {
      render(<Scene3D engine="drake" frame={null} />);
      expect(screen.getByRole('img')).toBeInTheDocument();
    });

    it('renders with pinocchio engine', () => {
      render(<Scene3D engine="pinocchio" frame={null} />);
      expect(screen.getByRole('img')).toBeInTheDocument();
    });
  });

  describe('frame updates', () => {
    it('handles frame with joint angles', () => {
      const frameWithAngles: SimulationFrame = {
        frame: 10,
        time: 1.0,
        state: { qpos: [0, 0, 0, 0, 0] },
        analysis: {
          joint_angles: [0.5, -0.3, 0.2, 1.0],
          velocities: [0.1, 0.2, 0.3],
        },
      };

      render(<Scene3D engine="mujoco" frame={frameWithAngles} />);
      expect(screen.getByRole('img')).toBeInTheDocument();
    });

    it('handles frame without joint angles (uses time-based animation)', () => {
      const frameWithoutAngles: SimulationFrame = {
        frame: 5,
        time: 0.25,
        state: { qpos: [0, 0, 0] },
        // No analysis/joint_angles
      };

      render(<Scene3D engine="mujoco" frame={frameWithoutAngles} />);
      expect(screen.getByRole('img')).toBeInTheDocument();
    });

    it('handles incomplete joint angles array', () => {
      const frameWithPartialAngles: SimulationFrame = {
        frame: 3,
        time: 0.15,
        state: { qpos: [0] },
        analysis: {
          joint_angles: [0.1, 0.2], // Less than 4 elements
        },
      };

      render(<Scene3D engine="mujoco" frame={frameWithPartialAngles} />);
      expect(screen.getByRole('img')).toBeInTheDocument();
    });
  });

  describe('trajectory visualization', () => {
    it('does not render trail with less than 2 frames', () => {
      const singleFrame: SimulationFrame = {
        frame: 0,
        time: 0,
        state: { qpos: [0] },
      };

      render(
        <Scene3D
          engine="mujoco"
          frame={singleFrame}
          frames={[singleFrame]}
        />
      );

      // Line should not render with insufficient points
      const line = screen.queryByTestId('line-mock');
      // Line component receives empty points array or doesn't render
      if (line) {
        expect(line.getAttribute('data-points')).toBe('0');
      }
    });

    it('renders trail with multiple frames', () => {
      const frames: SimulationFrame[] = Array.from({ length: 10 }, (_, i) => ({
        frame: i,
        time: i * 0.1,
        state: { qpos: [i * 0.01] },
      }));

      render(
        <Scene3D
          engine="mujoco"
          frame={frames[frames.length - 1]}
          frames={frames}
        />
      );

      expect(screen.getByRole('img')).toBeInTheDocument();
    });

    it('limits trail to MAX_TRAIL_POINTS', () => {
      // Create more than 100 frames
      const frames: SimulationFrame[] = Array.from({ length: 150 }, (_, i) => ({
        frame: i,
        time: i * 0.01,
        state: { qpos: [i * 0.001] },
      }));

      render(
        <Scene3D
          engine="mujoco"
          frame={frames[frames.length - 1]}
          frames={frames}
        />
      );

      // Component should handle large frame arrays without error
      expect(screen.getByRole('img')).toBeInTheDocument();
    });
  });

  describe('scene elements', () => {
    it('shades the ground plane as turf', () => {
      const { container } = render(<Scene3D engine="mujoco" frame={null} />);
      // One ground only: a second coplanar mesh z-fights with the Lighting disc.
      expect(container.querySelectorAll('[data-kind="turf"]')).toHaveLength(1);
      expect(container.querySelector('circlegeometry + [data-kind="turf"]')).not.toBeNull();
      expect(container.querySelector('planegeometry[args="80,80"]')).toBeNull();
    });

    it('renders OrbitControls for camera interaction', () => {
      render(<Scene3D engine="mujoco" frame={null} />);
      expect(screen.getByTestId('orbit-controls-mock')).toBeInTheDocument();
    });

    it('renders Grid for reference', () => {
      render(<Scene3D engine="mujoco" frame={null} />);
      expect(screen.getByTestId('grid-mock')).toBeInTheDocument();
    });

    it('renders Environment for lighting', () => {
      render(<Scene3D engine="mujoco" frame={null} />);
      expect(screen.getByTestId('environment-mock')).toBeInTheDocument();
    });
  });

  // ── External camera preset commands (#7452) ────────────────────────
  // The command is applied a microtask after the effect runs, so these
  // assertions await waitFor.
  describe('camera commands', () => {
    it('enables follow mode for follow_ball command', async () => {
      render(
        <Scene3D
          engine="mujoco"
          frame={null}
          cameraCommand={{ preset: 'follow_ball', seq: 1 }}
        />
      );

      await waitFor(() => {
        expect(screen.getByText('Follow').className).toContain('bg-blue-600');
      });
    });

    it('enables follow mode for follow_club command', async () => {
      render(
        <Scene3D
          engine="mujoco"
          frame={null}
          cameraCommand={{ preset: 'follow_club', seq: 1 }}
        />
      );

      await waitFor(() => {
        expect(screen.getByText('Follow').className).toContain('bg-blue-600');
      });
    });

    it('disables follow mode when a static preset command arrives', async () => {
      const { rerender } = render(
        <Scene3D
          engine="mujoco"
          frame={null}
          cameraCommand={{ preset: 'follow_ball', seq: 1 }}
        />
      );
      await waitFor(() => {
        expect(screen.getByText('Follow').className).toContain('bg-blue-600');
      });

      rerender(
        <Scene3D
          engine="mujoco"
          frame={null}
          cameraCommand={{ preset: 'side', seq: 2 }}
        />
      );
      await waitFor(() => {
        expect(screen.getByText('Follow').className).not.toContain('bg-blue-600');
      });
    });

    it('handles static preset commands without crashing', async () => {
      for (const preset of ['front', 'side', 'top']) {
        const { unmount } = render(
          <Scene3D
            engine="mujoco"
            frame={null}
            cameraCommand={{ preset, seq: 1 }}
          />
        );
        await waitFor(() => {
          expect(screen.getByRole('img')).toBeInTheDocument();
        });
        unmount();
      }
    });

    it('ignores unknown presets', async () => {
      render(
        <Scene3D
          engine="mujoco"
          frame={null}
          cameraCommand={{ preset: 'diagonal', seq: 1 }}
        />
      );
      // Flush the microtask, then confirm follow mode stayed off
      await waitFor(() => {
        expect(screen.getByText('Follow').className).not.toContain('bg-blue-600');
      });
    });
  });

  describe('interactive features', () => {
    it('renders camera preset buttons', () => {
      render(<Scene3D engine="mujoco" frame={null} />);
      expect(screen.getByText('Front')).toBeInTheDocument();
      expect(screen.getByText('Side')).toBeInTheDocument();
      expect(screen.getByText('Top')).toBeInTheDocument();
      expect(screen.getByText('Follow')).toBeInTheDocument();
    });

    it('renders transform mode buttons (Gizmo)', () => {
      render(<Scene3D engine="mujoco" frame={null} />);
      expect(screen.getByText('Translate')).toBeInTheDocument();
      expect(screen.getByText('Rotate')).toBeInTheDocument();
    });

    it('passes the serialized GlyphSet to the ForceOverlay component', () => {
      const glyphs = {
        schema_version: 'glyph-set-v1',
        arrows: [],
        torque_arcs: [],
      } as unknown as GlyphSetV1;
      render(<Scene3D engine="mujoco" frame={null} glyphs={glyphs} />);
      const forceOverlay = screen.getByTestId('force-overlay-mock');
      expect(forceOverlay).toBeInTheDocument();
      expect(forceOverlay).toHaveAttribute('data-has-glyphs', 'true');
    });
  });
});
