/**
 * useModalA11y tests (issue #7438).
 */

import { useState } from 'react';
import { createPortal } from 'react-dom';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { useModalA11y } from './useModalA11y';

function Dialog({
  isOpen,
  onClose,
}: {
  isOpen: boolean;
  onClose: () => void;
}) {
  const ref = useModalA11y<HTMLDivElement>(isOpen, onClose);
  if (!isOpen) return null;
  return (
    <div ref={ref} role="dialog" aria-label="test">
      <button>first</button>
      <button>middle</button>
      <button>last</button>
    </div>
  );
}

describe('useModalA11y', () => {
  it('moves focus to the first focusable element on open', () => {
    render(<Dialog isOpen onClose={vi.fn()} />);
    expect(screen.getByText('first')).toHaveFocus();
  });

  it('closes on Escape', () => {
    const onClose = vi.fn();
    render(<Dialog isOpen onClose={onClose} />);
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('wraps focus from the last element to the first on Tab', () => {
    render(<Dialog isOpen onClose={vi.fn()} />);
    const last = screen.getByText('last');
    last.focus();
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Tab' });
    expect(screen.getByText('first')).toHaveFocus();
  });

  it('wraps focus from the first element to the last on Shift+Tab', () => {
    render(<Dialog isOpen onClose={vi.fn()} />);
    const first = screen.getByText('first');
    first.focus();
    fireEvent.keyDown(screen.getByRole('dialog'), {
      key: 'Tab',
      shiftKey: true,
    });
    expect(screen.getByText('last')).toHaveFocus();
  });

  it('restores focus to the opener when closed', () => {
    function Harness() {
      const [open, setOpen] = useState(false);
      return (
        <>
          <button onClick={() => setOpen(true)}>opener</button>
          <Dialog isOpen={open} onClose={() => setOpen(false)} />
        </>
      );
    }
    render(<Harness />);
    const opener = screen.getByText('opener');
    opener.focus();
    fireEvent.click(opener);
    // dialog open, first focused
    expect(screen.getByText('first')).toHaveFocus();
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
    expect(opener).toHaveFocus();
  });
});

function Drawer({ close }: { close: () => void }) {
  const ref = useModalA11y<HTMLDivElement>(true, close);
  return (
    <div ref={ref} role="dialog" aria-label="parent">
      <div hidden>
        <button>hidden child</button>
      </div>
      <button>start</button>
      <button>end</button>
      <dialog aria-label="nested">
        <button>inside</button>
      </dialog>
      <div inert>
        <button>inert child</button>
      </div>
      <button tabIndex={-1}>programmatic</button>
      <input type="hidden" />
    </div>
  );
}

it('skips hidden, inert, closed and non-tabbable descendants at both ends', () => {
  render(<Drawer close={vi.fn()} />);
  const first = screen.getByText('start');
  const last = screen.getByText('end');
  expect(first).toHaveFocus();
  fireEvent.keyDown(first, { key: 'Tab', shiftKey: true });
  expect(last).toHaveFocus();
  fireEvent.keyDown(last, { key: 'Tab' });
  expect(first).toHaveFocus();
});

it('leaves Escape and Tab inside the child and resumes handling after it closes', () => {
  const close = vi.fn();
  render(<Drawer close={close} />);
  const inside = screen.getByText('inside');
  const modal = inside.closest('dialog')!;
  modal.open = true;
  inside.focus();
  expect(fireEvent.keyDown(inside, { key: 'Tab' })).toBe(true);
  fireEvent.keyDown(inside, { key: 'Escape' });
  expect(close).not.toHaveBeenCalled();
  modal.open = false;
  fireEvent.keyDown(screen.getByText('end'), { key: 'Escape' });
  expect(close).toHaveBeenCalledOnce();
});

describe('modal stack, focus restoration, and focusable filtering regressions', () => {
  it('ignores Escape and Tab inside a nested role="dialog" without aria-modal', () => {
    const close = vi.fn();
    function ParentWithPlainDialog() {
      const ref = useModalA11y<HTMLDivElement>(true, close);
      return (
        <div ref={ref} role="dialog" aria-label="parent">
          <button>parent start</button>
          <div role="dialog" aria-label="nested plain">
            <button>plain child</button>
          </div>
          <button>parent end</button>
        </div>
      );
    }
    render(<ParentWithPlainDialog />);
    const childBtn = screen.getByText('plain child');
    childBtn.focus();
    expect(fireEvent.keyDown(childBtn, { key: 'Tab' })).toBe(true);
    fireEvent.keyDown(childBtn, { key: 'Escape' });
    expect(close).not.toHaveBeenCalled();
  });

  it('closes only a portaled child modal on Escape even when focus moved back to parent', () => {
    const closeParent = vi.fn();
    const closeChild = vi.fn();
    function PortaledChild({ open, onClose }: { open: boolean; onClose: () => void }) {
      const ref = useModalA11y<HTMLDivElement>(open, onClose);
      if (!open) return null;
      return createPortal(
        <div ref={ref} role="dialog" aria-modal="true" aria-label="child">
          <button>child first</button>
          <button>child last</button>
        </div>,
        document.body,
      );
    }
    function StackHarness() {
      const [childOpen, setChildOpen] = useState(false);
      // Deliberately inline onClose to ensure parent re-renders preserve stack order.
      const ref = useModalA11y<HTMLDivElement>(true, () => closeParent());
      return (
        <div ref={ref} role="dialog" aria-modal="true" aria-label="parent">
          <button onClick={() => setChildOpen(true)}>open child</button>
          <PortaledChild
            open={childOpen}
            onClose={() => {
              closeChild();
              setChildOpen(false);
            }}
          />
        </div>
      );
    }
    render(<StackHarness />);
    const openBtn = screen.getByText('open child');
    fireEvent.click(openBtn);
    expect(screen.getByText('child first')).toHaveFocus();

    // Move focus back into the parent while the portaled child is still open.
    openBtn.focus();
    expect(openBtn).toHaveFocus();

    // Tab while focus is in parent pulls focus back into the top modal.
    fireEvent.keyDown(openBtn, { key: 'Tab' });
    expect(screen.getByText('child first')).toHaveFocus();

    // Move focus back into parent and press Escape: only child closes.
    openBtn.focus();
    fireEvent.keyDown(openBtn, { key: 'Escape' });
    expect(closeChild).toHaveBeenCalledTimes(1);
    expect(closeParent).not.toHaveBeenCalled();

    // Now parent is top of stack; Escape closes parent.
    fireEvent.keyDown(openBtn, { key: 'Escape' });
    expect(closeParent).toHaveBeenCalledTimes(1);
  });

  it('closes the open modal on Escape when focus falls back to document.body', () => {
    const onClose = vi.fn();
    render(
      <Dialog isOpen onClose={onClose} />,
    );
    (document.activeElement as HTMLElement | null)?.blur();
    expect(document.activeElement).toBe(document.body);
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it.each(['removed', 'disabled', 'hidden', 'inert'] as const)(
    'falls back from an unreachable (%s) opener instead of stranding focus on body',
    (mode) => {
      function RestoreHarness() {
        const [open, setOpen] = useState(false);
        return (
          <main>
            <button>fallback action</button>
            <button onClick={() => setOpen(true)}>opener</button>
            <Dialog isOpen={open} onClose={() => setOpen(false)} />
          </main>
        );
      }
      render(<RestoreHarness />);
      const opener = screen.getByText('opener') as HTMLButtonElement;
      const fallback = screen.getByText('fallback action');
      opener.focus();
      fireEvent.click(opener);
      expect(screen.getByText('first')).toHaveFocus();

      if (mode === 'removed') {
        opener.remove();
      } else if (mode === 'disabled') {
        opener.disabled = true;
      } else if (mode === 'hidden') {
        opener.hidden = true;
      } else {
        opener.setAttribute('inert', '');
      }

      fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
      expect(document.activeElement).not.toBe(document.body);
      expect(document.activeElement).toBe(fallback);
    },
  );

  it('falls back to main landmark when no other focusable control exists', () => {
    function OnlyOpenerHarness() {
      const [open, setOpen] = useState(false);
      return (
        <main>
          <button onClick={() => setOpen(true)}>sole opener</button>
          <Dialog isOpen={open} onClose={() => setOpen(false)} />
        </main>
      );
    }
    render(<OnlyOpenerHarness />);
    const opener = screen.getByText('sole opener') as HTMLButtonElement;
    opener.focus();
    fireEvent.click(opener);
    opener.disabled = true;
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
    expect(document.activeElement).toBe(screen.getByRole('main'));
  });

  it('restores focus to a CSS-hidden opener fallback and into a parent modal when child opener disappears', () => {
    function NestedFallbackHarness() {
      const [childOpen, setChildOpen] = useState(false);
      const [showChildOpener, setShowChildOpener] = useState(true);
      const parentRef = useModalA11y<HTMLDivElement>(true, vi.fn());
      return (
        <div ref={parentRef} role="dialog" aria-modal="true" aria-label="parent">
          <button>parent stay</button>
          {showChildOpener && (
            <button
              onClick={() => {
                setChildOpen(true);
                setShowChildOpener(false);
              }}
            >
              transient opener
            </button>
          )}
          <Dialog isOpen={childOpen} onClose={() => setChildOpen(false)} />
        </div>
      );
    }
    render(<NestedFallbackHarness />);
    const transient = screen.getByText('transient opener');
    transient.focus();
    fireEvent.click(transient);
    expect(screen.getByText('first')).toHaveFocus();
    fireEvent.keyDown(screen.getByLabelText('test'), { key: 'Escape' });
    expect(screen.getByText('parent stay')).toHaveFocus();
  });

  it('treats display:none opener as unreachable and moves focus to a visible fallback', () => {
    function CssHiddenHarness() {
      const [open, setOpen] = useState(false);
      return (
        <main>
          <button>visible sibling</button>
          <button onClick={() => setOpen(true)}>css opener</button>
          <Dialog isOpen={open} onClose={() => setOpen(false)} />
        </main>
      );
    }
    render(<CssHiddenHarness />);
    const opener = screen.getByText('css opener');
    const sibling = screen.getByText('visible sibling');
    opener.focus();
    fireEvent.click(opener);
    opener.style.display = 'none';
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
    expect(sibling).toHaveFocus();
  });

  it('excludes open nested dialogs and closed <details> contents in jsdom without checkVisibility', () => {
    function FilterDialog() {
      const ref = useModalA11y<HTMLDivElement>(true, vi.fn());
      return (
        <div ref={ref} role="dialog" aria-label="parent">
          <button>first</button>
          <dialog open aria-label="open native">
            <button>open native btn</button>
          </dialog>
          <div role="dialog" aria-modal="true" aria-label="open aria modal">
            <button>open modal btn</button>
          </div>
          <div role="dialog" aria-label="open plain">
            <button>open plain btn</button>
          </div>
          <details>
            <summary>More</summary>
            <button>folded btn</button>
            <details open>
              <summary>Inner summary</summary>
              <button>deep btn</button>
            </details>
          </details>
        </div>
      );
    }
    render(<FilterDialog />);
    const first = screen.getByText('first');
    const summary = screen.getByText('More');
    expect(first).toHaveFocus();
    fireEvent.keyDown(first, { key: 'Tab', shiftKey: true });
    expect(summary).toHaveFocus();
    fireEvent.keyDown(summary, { key: 'Tab' });
    expect(first).toHaveFocus();
  });

  it.each(['display-none', 'hidden-attr', 'inert-attr'] as const)(
    'does not intercept Tab or Escape when an open modal wrapper becomes hidden (%s)',
    (hideMode) => {
      const close = vi.fn();
      function HiddenWrapperHarness() {
        const ref = useModalA11y<HTMLElement>(true, close);
        return (
          <main>
            <button>page first</button>
            <button>page second</button>
            <div data-testid="drawer-wrapper" role="dialog" aria-modal="true" aria-label="Controls">
              <aside ref={ref}>
                <button>drawer close</button>
                <button>drawer action</button>
              </aside>
            </div>
          </main>
        );
      }

      render(<HiddenWrapperHarness />);
      const wrapper = screen.getByTestId('drawer-wrapper');
      const pageFirst = screen.getByText('page first');
      expect(screen.getByText('drawer close')).toHaveFocus();

      if (hideMode === 'display-none') {
        wrapper.style.display = 'none';
      } else if (hideMode === 'hidden-attr') {
        wrapper.hidden = true;
      } else {
        wrapper.setAttribute('inert', '');
      }

      pageFirst.focus();
      expect(pageFirst).toHaveFocus();
      // Tab and Escape must not be prevented or close the hidden drawer.
      expect(fireEvent.keyDown(pageFirst, { key: 'Tab' })).toBe(true);
      expect(fireEvent.keyDown(pageFirst, { key: 'Escape' })).toBe(true);
      expect(close).not.toHaveBeenCalled();

      // When the wrapper becomes visible again, the drawer resumes handling keys.
      if (hideMode === 'display-none') {
        wrapper.style.display = '';
      } else if (hideMode === 'hidden-attr') {
        wrapper.hidden = false;
      } else {
        wrapper.removeAttribute('inert');
      }

      expect(fireEvent.keyDown(pageFirst, { key: 'Tab' })).toBe(false);
      expect(screen.getByText('drawer close')).toHaveFocus();
      expect(fireEvent.keyDown(screen.getByText('drawer close'), { key: 'Escape' })).toBe(false);
      expect(close).toHaveBeenCalledTimes(1);
    },
  );

  it('delegates Tab and Escape to the topmost visible modal when a hidden modal is above it', () => {
    const closeVisible = vi.fn();
    const closeHidden = vi.fn();

    function HiddenChild({ open }: { open: boolean }) {
      const ref = useModalA11y<HTMLDivElement>(open, closeHidden);
      if (!open) return null;
      return (
        <div style={{ display: 'none' }}>
          <div ref={ref} role="dialog" aria-modal="true" aria-label="hidden child">
            <button>hidden child btn</button>
          </div>
        </div>
      );
    }

    function VisibleUnderHiddenHarness() {
      const [showHiddenTop, setShowHiddenTop] = useState(false);
      const parentRef = useModalA11y<HTMLDivElement>(true, closeVisible);
      return (
        <>
          <div ref={parentRef} role="dialog" aria-modal="true" aria-label="visible parent">
            <button onClick={() => setShowHiddenTop(true)}>parent first</button>
            <button>parent last</button>
          </div>
          <HiddenChild open={showHiddenTop} />
        </>
      );
    }

    render(<VisibleUnderHiddenHarness />);
    // Open the hidden child after parent mounted so it sits above parent on modalStack.
    fireEvent.click(screen.getByText('parent first'));
    const parentLast = screen.getByText('parent last');
    parentLast.focus();
    expect(fireEvent.keyDown(parentLast, { key: 'Tab' })).toBe(false);
    expect(screen.getByText('parent first')).toHaveFocus();

    fireEvent.keyDown(screen.getByText('parent first'), { key: 'Escape' });
    expect(closeVisible).toHaveBeenCalledTimes(1);
    expect(closeHidden).not.toHaveBeenCalled();
  });

  it('skips a hidden parent modal when restoring focus after a child modal closes', () => {
    function HiddenParentRestoreHarness() {
      const [childOpen, setChildOpen] = useState(false);
      const [parentHidden, setParentHidden] = useState(false);
      const parentRef = useModalA11y<HTMLElement>(true, vi.fn());
      return (
        <main>
          <button>page fallback</button>
          <div style={{ display: parentHidden ? 'none' : undefined }}>
            <aside ref={parentRef} role="dialog" aria-modal="true" aria-label="parent drawer">
              <button
                onClick={() => {
                  setChildOpen(true);
                  setParentHidden(true);
                }}
              >
                open child and hide parent
              </button>
            </aside>
          </div>
          {childOpen &&
            createPortal(
              <Dialog isOpen={childOpen} onClose={() => setChildOpen(false)} />,
              document.body,
            )}
        </main>
      );
    }

    render(<HiddenParentRestoreHarness />);
    const openChild = screen.getByText('open child and hide parent');
    openChild.focus();
    fireEvent.click(openChild);
    expect(screen.getByText('first')).toHaveFocus();

    fireEvent.keyDown(screen.getByLabelText('test'), { key: 'Escape' });
    expect(screen.getByText('page fallback')).toHaveFocus();
  });
});
