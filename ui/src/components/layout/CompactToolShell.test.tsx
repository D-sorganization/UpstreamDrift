import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { ToolShell } from './ToolShell';

let narrow = true;
let resize: () => void;
beforeEach(() => {
  narrow = true;
  vi.spyOn(window, 'matchMedia').mockImplementation(
    (query) =>
      ({
        matches: narrow && query.includes('1023px'),
        addEventListener: (_type: string, update: () => void) => {
          if (query.includes('1023px')) resize = update;
        },
        removeEventListener: vi.fn(),
      }) as unknown as MediaQueryList,
  );
  // jsdom lacks the native modal methods. Test the real top layer in Chromium.
  const proto = HTMLDialogElement.prototype;
  const { showModal, close } = proto;
  proto.showModal = function () {
    this.open = true;
  };
  proto.close = function () {
    this.open = false;
  };
  return () => {
    Object.assign(proto, { showModal, close });
  };
});
afterEach(() => {
  vi.restoreAllMocks();
});

it('offers steps and next action without replacing the active tool on resize', async () => {
  const step = vi.fn(),
    next = vi.fn(),
    user = userEvent.setup();
  render(
    <ToolShell
      toolName="Video Analyzer"
      navRailSteps={[
        { id: 'a', label: 'Clip', active: true, onClick: step },
        { id: 'b', label: 'Report', disabled: true },
      ]}
      nextStep={{ title: 'Compare', actionLabel: 'Review', onAction: next }}
    >
      <input aria-label="Coach note" />
    </ToolShell>,
  );
  const input = screen.getByRole('textbox');
  await user.type(input, 'Observe the wrist');
  expect(screen.queryByRole('navigation', { name: 'Tool Navigation Rail' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Review' })).toBeNull();
  const toggle = screen.getByRole('button', { name: 'Tool Menu' });
  toggle.focus();
  await user.keyboard('{Enter}');
  const dialog = screen.getByRole('dialog', { name: 'Tool Menu' });
  expect(within(dialog).getByRole('navigation', { name: 'Breadcrumb' })).toBeVisible();
  expect(within(dialog).getByRole('button', { name: /Report/ })).toBeDisabled();
  await user.click(within(dialog).getByRole('button', { name: /Clip/ }));
  expect(step).toHaveBeenCalledOnce();
  expect(dialog).not.toBeVisible();
  await user.click(toggle);
  await user.click(within(dialog).getByRole('button', { name: 'Review' }));
  expect(next).toHaveBeenCalledOnce();
  expect(dialog).not.toBeVisible();
  act(() => {
    narrow = false;
    resize();
  });
  expect(screen.queryByRole('button', { name: 'Tool Menu' })).toBeNull();
  expect(screen.getByRole('navigation', { name: 'Tool Navigation Rail' })).toBeVisible();
  fireEvent.click(screen.getByTestId('nav-rail-toggle'));
  expect(screen.getByRole('button', { name: /Clip/ })).toBeVisible();
  act(() => {
    narrow = true;
    resize();
  });
  expect(screen.getByRole('textbox')).toBe(input);
  expect(input).toHaveValue('Observe the wrist');
});

it('retains overview, workspace links and close control without custom steps', () => {
  render(
    <ToolShell toolName="Matched Swings" description="Inspect a match" workspaceId="capture_analyze">
      <div>Viewer</div>
    </ToolShell>,
  );
  fireEvent.click(screen.getByRole('button', { name: 'Tool Menu' }));
  const dialog = screen.getByRole('dialog', { name: 'Tool Menu' });
  expect(within(dialog).getByText('Overview')).toBeVisible();
  expect(within(dialog).getByText('Inspect a match')).toBeVisible();
  expect(within(dialog).getByRole('link', { name: 'Capture & Analyze' })).toBeVisible();
  fireEvent.click(within(dialog).getByRole('button', { name: 'Close Menu' }));
  expect(dialog).not.toBeVisible();
});
