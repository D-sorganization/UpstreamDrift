/**
 * Integration tests for the complete simulation workflow.
 *
 * These tests verify that multiple components work together correctly,
 * simulating realistic user workflows through the application.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render } from '@testing-library/react';
import { screen, fireEvent, waitFor } from '@testing-library/dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ToastProvider } from '@/components/ui/Toast';
import { useEngineStore } from '@/stores/useEngineStore';
import { useSimulationStore } from '@/stores/useSimulationStore';

// Use actual components - don't mock the internal ones for integration tests
// Only mock external dependencies (WebSocket, API calls)

// Mock WebSocket
class MockWebSocket {
  static instances: MockWebSocket[] = [];
  // WebSocket ready state constants
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;

  url: string;
  readyState: number = 0;
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  sentMessages: string[] = [];

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
    // Simulate async connection
    setTimeout(() => this.simulateOpen(), 10);
  }

  send(data: string) {
    this.sentMessages.push(data);
    // Auto-respond with simulation frames
    const parsed = JSON.parse(data);
    if (parsed.action === 'start') {
      if (this.onmessage) {
        this.onmessage(
          new MessageEvent('message', {
            data: JSON.stringify({ status: 'running' }),
          }),
        );
      }
      this.startSimulationFrames();
    }
  }

  close(code?: number) {
    this.readyState = 3;
    if (this.onclose) {
      this.onclose(new CloseEvent('close', { code: code || 1000, wasClean: true }));
    }
  }

  simulateOpen() {
    this.readyState = 1;
    if (this.onopen) {
      this.onopen(new Event('open'));
    }
  }

  startSimulationFrames() {
    // Simulate sending frames - longer running simulation for testing pause/stop
    let frameNum = 0;
    const maxFrames = 50; // More frames to allow testing pause/stop
    const sendFrame = () => {
      if (this.readyState !== 1 || frameNum >= maxFrames) {
        if (this.onmessage && this.readyState === 1) {
          this.onmessage(new MessageEvent('message', {
            data: JSON.stringify({ status: 'complete' }),
          }));
        }
        return;
      }

      if (this.onmessage) {
        this.onmessage(new MessageEvent('message', {
          data: JSON.stringify({
            frame: frameNum,
            time: frameNum * 0.02,
            state: { qpos: [0.1 * frameNum] },
            analysis: { joint_angles: [0.5, 0.3, 0.2, 0.1] },
          }),
        }));
      }
      frameNum++;
      setTimeout(sendFrame, 50); // Slower frame rate
    };
    setTimeout(sendFrame, 20);
  }

  static reset() {
    MockWebSocket.instances = [];
  }

  static getLastInstance(): MockWebSocket | undefined {
    return MockWebSocket.instances[MockWebSocket.instances.length - 1];
  }
}

// The DOM canvas stub has no GPU. Material maps have dedicated Three tests.
vi.mock('@/avatar/Surface', () => ({ Surface: () => null }));

// Mock react-three-fiber since we can't render WebGL in tests
vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="canvas-mock">{children}</div>
  ),
  useFrame: vi.fn(),
}));

vi.mock('@react-three/drei', () => ({
  OrbitControls: () => null,
  Grid: () => null,
  Environment: () => null,
  Line: () => null,
}));

vi.mock('three', () => ({
  Group: class { },
  Mesh: class { },
  ACESFilmicToneMapping: 4,
}));

// Lighting needs a live WebGL renderer; it is covered by Lighting.test.ts.
vi.mock('@/scene/Lighting', () => ({
  Lighting: () => null,
}));

// Import after mocks
import { SimulationPage } from '@/pages/Simulation';

const WORKFLOW_INTEGRATION_TIMEOUT_MS = 30_000;

const expectEngineOption = async (engineName: RegExp) => {
  await waitFor(() => {
    expect(screen.getByRole('radio', { name: engineName })).toBeInTheDocument();
  });
};

const createTestWrapper = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        staleTime: 0,
      },
    },
  });

  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>
      <ToastProvider>{children}</ToastProvider>
    </QueryClientProvider>
  );
};

describe('Simulation Workflow Integration', () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    MockWebSocket.reset();
    vi.stubGlobal('WebSocket', MockWebSocket);

    // Reset stores to clean state
    useEngineStore.getState().resetEngines();
    useSimulationStore.getState().resetParameters();

    // Mock fetch for engines API
    // Mock fetch for engines API
    global.fetch = vi.fn().mockImplementation((url: string) => {
      // Mock probe endpoint
      if (url.includes('/probe')) {
        // Pinocchio is not available in these tests
        if (url.includes('pinocchio')) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ available: false }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ available: true }),
        });
      }

      // Mock load endpoint
      if (url.includes('/load')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({
            status: 'loaded',
            version: '1.0.0',
            capabilities: ['rigid_body']
          }),
        });
      }

      return Promise.reject(new Error(`Unknown endpoint: ${url}`));
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  describe('complete simulation flow', () => {
    it('allows user to select engine, start, and view simulation', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      // Wait for engines to be listed (from registry)
      await expectEngineOption(/mujoco/i);

      // Click Load button for MuJoCo
      const loadButton = screen.getByRole('button', { name: /load mujoco/i });
      fireEvent.click(loadButton);

      // Verify Ready state after loading
      await waitFor(() => {
        expect(screen.getByText('Ready')).toBeInTheDocument();
      });
      expect(screen.getByText(/start simulation to view live data/i)).toBeInTheDocument();

      // Click start button
      const startButton = screen.getByRole('button', { name: /start simulation/i });
      fireEvent.click(startButton);

      // Advance timers to allow WebSocket to connect
      await vi.advanceTimersByTimeAsync(50);

      // Verify simulation starts
      const ws = MockWebSocket.getLastInstance();
      expect(ws).toBeDefined();
      expect(ws!.url).toContain('mujoco');

      // Advance timers for frames to be received
      await vi.advanceTimersByTimeAsync(200);

      // Verify we received frames - check for Frame text pattern
      expect(screen.getByText(/Frame \d+/)).toBeInTheDocument();
    }, WORKFLOW_INTEGRATION_TIMEOUT_MS);

    it('allows switching engines before starting simulation', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      // Wait for engines to be listed
      await expectEngineOption(/mujoco/i);
      await expectEngineOption(/drake/i);

      // Load Drake
      const loadDrakeBtn = screen.getByRole('button', { name: /load drake/i });
      fireEvent.click(loadDrakeBtn);

      // Wait for Drake to load
      await waitFor(() => {
        const drakeButton = screen.getByRole('radio', { name: /drake/i });
        expect(drakeButton).not.toBeDisabled();
      });

      // Select drake engine
      const drakeRadio = screen.getByRole('radio', { name: /drake/i });
      fireEvent.click(drakeRadio);

      // Start simulation
      const startButton = screen.getByRole('button', { name: /start simulation/i });
      fireEvent.click(startButton);

      await vi.advanceTimersByTimeAsync(50);

      // Verify WebSocket connects to drake endpoint
      const ws = MockWebSocket.getLastInstance();
      expect(ws!.url).toContain('drake');
    });

    it('disables engine switching while simulation is running', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      await expectEngineOption(/mujoco/i);

      // Load MuJoCo
      fireEvent.click(screen.getByRole('button', { name: /load mujoco/i }));

      // Wait for Ready
      await waitFor(() => {
        expect(screen.getByText('Ready')).toBeInTheDocument();
      });

      // Start simulation
      fireEvent.click(screen.getByRole('button', { name: /start simulation/i }));

      await vi.advanceTimersByTimeAsync(50);

      // Engine radios should be disabled
      await waitFor(() => {
        const radios = screen.getAllByRole('radio');
        radios.forEach((radio) => {
          expect(radio).toBeDisabled();
        });
      });
    });
  });

  describe('pause and resume workflow', () => {
    it('allows pausing and resuming simulation', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      await expectEngineOption(/mujoco/i);

      // Load MuJoCo
      fireEvent.click(screen.getByRole('button', { name: /load mujoco/i }));

      // Wait for Ready
      await waitFor(() => {
        expect(screen.getByText('Ready')).toBeInTheDocument();
      });

      // Start simulation
      fireEvent.click(screen.getByRole('button', { name: /start simulation/i }));

      // Wait for WebSocket to connect and simulation to start
      await vi.advanceTimersByTimeAsync(50);

      // Verify simulation is running
      await waitFor(() => {
        expect(screen.getByRole('button', { name: /pause simulation/i })).toBeInTheDocument();
      }, { timeout: 500 });

      // Click pause
      const pauseButton = screen.getByRole('button', { name: /pause simulation/i });
      fireEvent.click(pauseButton);

      // Verify pause command was sent to WebSocket
      const ws = MockWebSocket.getLastInstance();
      expect(ws).toBeDefined();
      const pauseMessage = ws!.sentMessages.find((m) => {
        try {
          return JSON.parse(m).action === 'pause';
        } catch {
          return false;
        }
      });
      expect(pauseMessage).toBeDefined();

      // Resume button should appear after pause
      await waitFor(() => {
        expect(screen.getByRole('button', { name: /resume simulation/i })).toBeInTheDocument();
      }, { timeout: 500 });

      // Click resume
      fireEvent.click(screen.getByRole('button', { name: /resume simulation/i }));

      // Verify resume command was sent
      const resumeMessage = ws!.sentMessages.find((m) => {
        try {
          return JSON.parse(m).action === 'resume';
        } catch {
          return false;
        }
      });
      expect(resumeMessage).toBeDefined();
    });
  });

  describe('stop workflow', () => {
    it('allows stopping simulation and returning to ready state', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      await expectEngineOption(/mujoco/i);

      // Load MuJoCo
      fireEvent.click(screen.getByRole('button', { name: /load mujoco/i }));

      // Wait for Ready
      await waitFor(() => {
        expect(screen.getByText('Ready')).toBeInTheDocument();
      });

      // Start simulation
      fireEvent.click(screen.getByRole('button', { name: /start simulation/i }));

      // Wait for WebSocket to connect
      await vi.advanceTimersByTimeAsync(50);

      // Stop button should be visible
      await waitFor(() => {
        expect(screen.getByRole('button', { name: /stop simulation/i })).toBeInTheDocument();
      }, { timeout: 500 });

      // Click stop
      const stopButton = screen.getByRole('button', { name: /stop simulation/i });
      fireEvent.click(stopButton);

      // Verify stop command was sent
      const ws = MockWebSocket.getLastInstance();
      expect(ws).toBeDefined();
      const stopMessage = ws!.sentMessages.find((m) => {
        try {
          return JSON.parse(m).action === 'stop';
        } catch {
          return false;
        }
      });
      expect(stopMessage).toBeDefined();

      // Wait for state to update
      await vi.advanceTimersByTimeAsync(100);

      // Should return to ready state
      await waitFor(() => {
        expect(screen.getByText('Ready')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /start simulation/i })).toBeInTheDocument();
      }, { timeout: 1000 });
    });
  });

  describe('error handling', () => {
    it('handles engine loading failure gracefully', async () => {
      // Override fetch to fail
      global.fetch = vi.fn().mockRejectedValue(new Error('Network error'));

      render(<SimulationPage />, { wrapper: createTestWrapper() });

      await expectEngineOption(/mujoco/i);

      // Try to load
      fireEvent.click(screen.getByRole('button', { name: /load mujoco/i }));

      // Should show error state (Retry button)
      await waitFor(() => {
        expect(screen.getByText('Retry')).toBeInTheDocument();
      });
    });

    it('shows unavailable engines as disabled before any load attempt', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      await expectEngineOption(/pinocchio/i);

      // #6900: the page probes availability on mount. Pinocchio's probe reports
      // it as not installed, so it must render as a disabled "Unavailable"
      // control — never offering a Load action the user can't fulfil.
      await waitFor(() => {
        const unavailableBtn = screen.getByRole('button', {
          name: /pinocchio engine not installed/i,
        });
        expect(unavailableBtn).toBeDisabled();
        expect(unavailableBtn).toHaveTextContent('Unavailable');
      });

      // MuJoCo's probe says available, so it remains loadable.
      expect(
        screen.getByRole('button', { name: /load mujoco/i }),
      ).toBeEnabled();
    });
  });

  describe('live analysis display', () => {
    it('displays simulation state during running simulation', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      await expectEngineOption(/mujoco/i);

      // Load MuJoCo
      fireEvent.click(screen.getByRole('button', { name: /load mujoco/i }));

      // Wait for Ready
      await waitFor(() => {
        expect(screen.getByText('Ready')).toBeInTheDocument();
      });

      // Start simulation
      fireEvent.click(screen.getByRole('button', { name: /start simulation/i }));

      await vi.advanceTimersByTimeAsync(200);

      // Live analysis panel should show state data
      await waitFor(() => {
        expect(screen.getByText('Simulation State')).toBeInTheDocument();
        // JSON state should be displayed
        expect(screen.getByText(/"qpos"/)).toBeInTheDocument();
      });
    });
  });

  describe('3D visualization', () => {
    it('renders 3D scene component', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      // Scene3D should be rendered (as mocked Canvas)
      expect(screen.getByTestId('canvas-mock')).toBeInTheDocument();
    });

    it('3D scene has accessibility attributes', async () => {
      render(<SimulationPage />, { wrapper: createTestWrapper() });

      const scene = screen.getByRole('img', {
        name: /3D golf swing simulation visualization/i,
      });
      expect(scene).toBeInTheDocument();
      expect(scene).toHaveAttribute('tabIndex', '0');
    });
  });
});

describe('Multi-session workflow', () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    MockWebSocket.reset();
    vi.stubGlobal('WebSocket', MockWebSocket);

    // Reset stores to clean state
    useEngineStore.getState().resetEngines();
    useSimulationStore.getState().resetParameters();

    global.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes('/probe')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve({ available: true }) });
      }
      if (url.includes('/load')) {
        return Promise.resolve({ ok: true, json: () => Promise.resolve({ status: 'loaded' }) });
      }
      return Promise.reject(new Error(`Unknown endpoint: ${url}`));
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('creates new WebSocket connection on each simulation start', async () => {
    render(<SimulationPage />, { wrapper: createTestWrapper() });

    await expectEngineOption(/mujoco/i);

    // Load MuJoCo once
    fireEvent.click(screen.getByRole('button', { name: /load mujoco/i }));

    // Wait for Ready
    await waitFor(() => {
      expect(screen.getByText('Ready')).toBeInTheDocument();
    });

    // First simulation - start it
    fireEvent.click(screen.getByRole('button', { name: /start simulation/i }));

    // Wait for WebSocket to connect
    await vi.advanceTimersByTimeAsync(50);

    const firstWsCount = MockWebSocket.instances.length;
    expect(firstWsCount).toBeGreaterThan(0);

    // Stop the simulation manually
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /stop simulation/i })).toBeInTheDocument();
    }, { timeout: 500 });

    fireEvent.click(screen.getByRole('button', { name: /stop simulation/i }));

    // Wait for state to settle
    await vi.advanceTimersByTimeAsync(100);

    // Wait for ready state
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /start simulation/i })).toBeInTheDocument();
    }, { timeout: 1000 });

    // Start second simulation
    fireEvent.click(screen.getByRole('button', { name: /start simulation/i }));
    await vi.advanceTimersByTimeAsync(50);

    // New WebSocket should be created
    expect(MockWebSocket.instances.length).toBeGreaterThan(firstWsCount);
  });
});
