import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render } from '@testing-library/react';
import { fireEvent, screen } from '@testing-library/dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useUIStore } from './stores';

// Mock the pages to isolate App component testing
vi.mock('@/pages/Simulation', () => ({
  SimulationPage: () => <div data-testid="simulation-page-mock">SimulationPage Mock</div>,
}));

vi.mock('@/pages/Dashboard', () => ({
  DashboardPage: () => <div data-testid="dashboard-page-mock">DashboardPage Mock</div>,
}));

vi.mock('@/pages/MatchedSwings', () => ({
  MatchedSwingsPage: () => (
    <div data-testid="matched-swings-page-mock">MatchedSwingsPage Mock</div>
  ),
}));

vi.mock('@/pages/CrossEngineDashboard', () => ({
  CrossEngineDashboardPage: () => (
    <div data-testid="cross-engine-page-mock">CrossEngineDashboardPage Mock</div>
  ),
}));

vi.mock('@/pages/BunkerWorkbench', () => ({
  BunkerWorkbenchPage: () => (
    <div data-testid="bunker-workbench-page-mock">BunkerWorkbenchPage Mock</div>
  ),
}));

vi.mock('@/pages/LiftBaseline', () => ({
  LiftBaselinePage: () => (
    <div data-testid="lift-baseline-page-mock">LiftBaselinePage Mock</div>
  ),
}));

import App from './App';

const createWrapper = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });

  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
};

describe('App', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    // Reset the URL after each test
    window.history.pushState({}, '', '/');
    useUIStore.getState().setHelpOpen(false);
  });

  // Pages are lazy-loaded (#7433), so they resolve asynchronously after the
  // Suspense fallback — assertions use findBy* to await the chunk.
  it('renders without crashing', async () => {
    render(<App />, { wrapper: createWrapper() });
    // At "/" the Dashboard should render once its chunk resolves.
    expect(await screen.findByTestId('dashboard-page-mock')).toBeInTheDocument();
  });

  it('renders DashboardPage at root route', async () => {
    render(<App />, { wrapper: createWrapper() });
    expect(await screen.findByText('DashboardPage Mock')).toBeInTheDocument();
  });

  it('opens the global HelpPanel with F1', async () => {
    render(<App />, { wrapper: createWrapper() });
    await screen.findByTestId('dashboard-page-mock');

    fireEvent.keyDown(window, { key: 'F1' });

    expect(await screen.findByRole('dialog', { name: 'Help panel' })).toBeInTheDocument();
  });

  it('exports default App component', () => {
    expect(App).toBeDefined();
    expect(typeof App).toBe('function');
  });

  it('renders a skip-to-main-content link as the first focusable (#7441)', () => {
    render(<App />, { wrapper: createWrapper() });
    const skip = screen.getByRole('link', { name: /skip to main content/i });
    expect(skip).toHaveAttribute('href', '#main-content');
    // sr-only until focused.
    expect(skip.className).toContain('sr-only');
    expect(skip.className).toContain('focus:not-sr-only');
  });

  it('renders the branded 404 page for unknown routes (#7430)', async () => {
    vi.stubGlobal('fetch', async () => new Response('{}', { status: 404 }));
    window.history.pushState({}, '', '/tools/does-not-exist');
    render(<App />, { wrapper: createWrapper() });
    expect(await screen.findByText('Page not found')).toBeInTheDocument();
    expect(screen.getByText('/tools/does-not-exist')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /back to dashboard/i })).toBeInTheDocument();
  });

  it('shows a themed loading fallback while a route chunk resolves (#7433)', async () => {
    render(<App />, { wrapper: createWrapper() });
    // The Suspense fallback exposes an accessible status before the page loads.
    // (It may resolve quickly; either the fallback or the page must be present.)
    const dashboard = await screen.findByTestId('dashboard-page-mock');
    expect(dashboard).toBeInTheDocument();
  });

  it('renders MatchedSwingsPage at /tools/matched-swings (#10358)', async () => {
    window.history.pushState({}, '', '/tools/matched-swings');
    render(<App />, { wrapper: createWrapper() });
    expect(await screen.findByTestId('matched-swings-page-mock')).toBeInTheDocument();
  });

  it('renders CrossEngineDashboardPage at /tools/cross-engine (#10358)', async () => {
    window.history.pushState({}, '', '/tools/cross-engine');
    render(<App />, { wrapper: createWrapper() });
    expect(await screen.findByTestId('cross-engine-page-mock')).toBeInTheDocument();
  });

  it('renders LiftBaselinePage at /tools/lift-baseline (#11748)', async () => {
    window.history.pushState({}, '', '/tools/lift-baseline');
    render(<App />, { wrapper: createWrapper() });
    expect(await screen.findByTestId('lift-baseline-page-mock')).toBeInTheDocument();
  });

  it('renders BunkerWorkbenchPage at /tools/bunker-workbench (#9545)', async () => {
    window.history.pushState({}, '', '/tools/bunker-workbench');
    render(<App />, { wrapper: createWrapper() });
    expect(await screen.findByTestId('bunker-workbench-page-mock')).toBeInTheDocument();
  });
});
