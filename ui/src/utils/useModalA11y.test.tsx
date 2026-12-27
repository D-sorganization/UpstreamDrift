/**
 * useModalA11y tests (issue #7438).
 */

import { useState } from 'react';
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

function Collapsed({ close }: { close: () => void }) {
  const ref = useModalA11y<HTMLDivElement>(true, close);
  return (
    <div ref={ref} role="dialog" aria-label="drawer">
      <button>start</button>
      <details>
        <summary>More</summary>
        <button>folded</button>
      </details>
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

it('wraps at the last control the browser shows, including a disclosure summary', () => {
  render(<Collapsed close={vi.fn()} />);
  // jsdom computes no layout. Report what a browser does for a closed <details>.
  screen.getByText('folded').checkVisibility = () => false;
  const first = screen.getByText('start');
  const summary = screen.getByText('More');
  summary.tabIndex = 0;
  summary.focus();
  fireEvent.keyDown(summary, { key: 'Tab' });
  expect(first).toHaveFocus();
  fireEvent.keyDown(first, { key: 'Tab', shiftKey: true });
  expect(summary).toHaveFocus();
});
