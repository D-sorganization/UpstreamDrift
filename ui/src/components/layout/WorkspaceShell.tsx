import { useState } from 'react';
import type { ReactNode } from 'react';
import { useModalA11y } from '@/utils/useModalA11y';

export interface WorkspaceShellProps {
  /** Optional top bar or tool header spanning the full width above sidebars. */
  topBar?: ReactNode;
  /** Left sidebar content (controls). Omit for a two-column layout. */
  leftPanel?: ReactNode;
  /** Right sidebar content (live data / inspectors). Omit to hide. */
  rightPanel?: ReactNode;
  /** Optional full-width strip below the main area (e.g. a plot strip). */
  bottomPanel?: ReactNode;
  /** Main content (3D viewport, canvas, etc.). */
  children: ReactNode;
  /** Accessible labels for the drawer toggle buttons. */
  leftPanelLabel?: string;
  rightPanelLabel?: string;
  /** Tailwind width classes for the docked left column (lg+ only). */
  leftPanelWidthClass?: string;
  /** Extra classes for the outer container (rarely needed). */
  className?: string;
}

// Dock and drawer must change visibility at the same breakpoint for each side.
const PANELS = {
  left: { dock: 'lg:flex', drawer: 'lg:hidden' },
  right: { dock: 'xl:flex', drawer: 'xl:hidden' },
} as const;
type Side = keyof typeof PANELS;

const ASIDE_BASE =
  'flex flex-col flex-shrink-0 bg-gray-800 overflow-y-auto min-h-0';

/**
 * Canonical responsive workspace frame (UI/UX #7415).
 *
 * Replaces the bespoke `w-80`/`w-72` fixed-width aside markup that every
 * multi-panel page hand-rolled. Controls dock at lg and details at xl.
 * Below its own breakpoint each panel remains available in a drawer,
 * including on narrow windows and Tauri popouts.
 *
 * The `min-w-0`/`min-h-0` on the `<main>` element is load-bearing: without it
 * a flex child containing a WebGL canvas refuses to shrink below its content
 * size and overflows (see #7416).
 */
export function WorkspaceShell({
  topBar,
  leftPanel,
  rightPanel,
  bottomPanel,
  children,
  leftPanelLabel = 'Controls',
  rightPanelLabel = 'Details',
  leftPanelWidthClass = 'lg:w-72 xl:w-80',
  className = '',
}: WorkspaceShellProps) {
  const [leftOpen, setLeftOpen] = useState(false);
  const [rightOpen, setRightOpen] = useState(false);

  const hasLeft = leftPanel != null;
  const hasRight = rightPanel != null;
  const toolbar = hasRight ? PANELS.right.drawer : PANELS.left.drawer;

  return (
    <div
      className={`flex flex-col ${className.includes('h-') ? '' : 'h-screen'} bg-gray-900 overflow-hidden ${className}`.trim()}
    >
      {topBar != null && (
        <div className="flex-shrink-0 z-10">{topBar}</div>
      )}
      {/* Hide the toolbar only when all supplied panels are docked. */}
      {(hasLeft || hasRight) && (
        <div className={`flex ${toolbar} items-center gap-2 bg-surface border-b border-token-border px-3 py-2 flex-shrink-0`}>
          {hasLeft && (
            <DrawerToggle
              side="left"
              label={leftPanelLabel}
              expanded={leftOpen}
              onClick={() => setLeftOpen(true)}
            />
          )}
          {hasRight && (
            <DrawerToggle
              side="right"
              label={rightPanelLabel}
              expanded={rightOpen}
              onClick={() => setRightOpen(true)}
            />
          )}
        </div>
      )}

      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Left: docked column at lg+; overlay drawer below. */}
        {hasLeft && (
          <>
            <aside
              className={`${ASIDE_BASE} border-r border-token-border hidden ${PANELS.left.dock} ${leftPanelWidthClass}`}
            >
              {leftPanel}
            </aside>
            <DrawerOverlay
              open={leftOpen}
              side="left"
              label={leftPanelLabel}
              onClose={() => setLeftOpen(false)}
            >
              {leftPanel}
            </DrawerOverlay>
          </>
        )}

        {/* Main: must be allowed to shrink (#7416). The id is the skip-link
            target (#7441) so keyboard users can jump past the sidebars. */}
        <main
          id="main-content"
          tabIndex={-1}
          className="flex-1 flex flex-col min-w-0 min-h-0 relative"
        >
          <div className="flex-1 flex flex-col min-w-0 min-h-0">{children}</div>
          {bottomPanel != null && (
            <div className="flex-shrink-0">{bottomPanel}</div>
          )}
        </main>

        {/* Right: docked column at xl+; overlay drawer below. */}
        {hasRight && (
          <>
            <aside
              className={`${ASIDE_BASE} border-l border-token-border hidden ${PANELS.right.dock} xl:w-72`}
            >
              {rightPanel}
            </aside>
            <DrawerOverlay
              open={rightOpen}
              side="right"
              label={rightPanelLabel}
              onClose={() => setRightOpen(false)}
            >
              {rightPanel}
            </DrawerOverlay>
          </>
        )}
      </div>
    </div>
  );
}

interface DrawerToggleProps {
  side: Side;
  label: string;
  expanded: boolean;
  onClick: () => void;
}

function DrawerToggle({ side, label, expanded, onClick }: DrawerToggleProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-expanded={expanded}
      className={`${PANELS[side].drawer} ${side === 'right' ? 'ml-auto' : ''} inline-flex items-center justify-center gap-1.5 min-h-[44px] min-w-[44px] px-3 py-1 text-xs font-medium rounded-md bg-(--sidekick-color-surface-muted) hover:bg-(--sidekick-color-selection) text-token-text sidekick-focus-ring`}
    >
      <span aria-hidden="true">☰</span>
      {label}
    </button>
  );
}

interface DrawerOverlayProps {
  open: boolean;
  side: Side;
  label: string;
  onClose: () => void;
  children: ReactNode;
}

function DrawerOverlay({
  open,
  side,
  label,
  onClose,
  children,
}: DrawerOverlayProps) {
  const panel = useModalA11y<HTMLElement>(open, onClose);
  if (!open) return null;
  const sideClasses =
    side === 'left'
      ? 'left-0 border-r border-gray-700'
      : 'right-0 border-l border-gray-700';
  return (
    <div className={`${PANELS[side].drawer} fixed inset-0 z-50 flex`} role="dialog" aria-modal="true" aria-label={label}>
      {/* Backdrop */}
      <button
        type="button"
        aria-label={`Close ${label}`}
        tabIndex={-1}
        onClick={onClose}
        className="absolute inset-0 bg-black/60"
      />
      <aside
        ref={panel}
        className={`${ASIDE_BASE} absolute inset-y-0 w-72 max-w-[85vw] ${sideClasses} shadow-xl`}
      >
        <div className="flex items-center justify-between px-3 py-2 border-b border-gray-700 flex-shrink-0">
          <span className="text-sm font-semibold text-gray-200">{label}</span>
          <button
            type="button"
            onClick={onClose}
            aria-label={`Close ${label}`}
            className="sidekick-focus-ring min-h-11 min-w-11 rounded text-token-muted hover:text-token-text"
          >
            <span aria-hidden="true">✕</span>
          </button>
        </div>
        {children}
      </aside>
    </div>
  );
}
