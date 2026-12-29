import { StrictMode } from 'react';
import { render, screen } from '@testing-library/react';
import { it, expect, vi } from 'vitest';
import { nativeDialogRef } from './nativeDialogRef';

function Mounted({ open }: { open: boolean }) {
  return open ? (
    <dialog ref={nativeDialogRef} aria-label="study">
      <button>Done</button>
    </dialog>
  ) : null;
}

it('opens each mounted dialog once and closes before removal, including Strict Mode replay', () => {
  const proto = HTMLDialogElement.prototype;
  const opened = Object.getOwnPropertyDescriptor(proto, 'showModal');
  const closed = Object.getOwnPropertyDescriptor(proto, 'close');
  const showModal = vi.fn(function (this: HTMLDialogElement) {
    this.open = true;
  });
  const attached: boolean[] = [];
  const close = vi.fn(function (this: HTMLDialogElement) {
    attached.push(this.isConnected);
    this.open = false;
  });
  Object.defineProperties(proto, {
    showModal: { configurable: true, value: showModal },
    close: { configurable: true, value: close },
  });
  try {
    const draw = (open: boolean) => (
      <StrictMode>
        <Mounted open={open} />
      </StrictMode>
    );
    const subject = render(draw(true));
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    const count = showModal.mock.calls.length;
    subject.rerender(draw(true));
    expect(showModal).toHaveBeenCalledTimes(count);
    subject.rerender(draw(false));
    expect(screen.queryByRole('dialog')).toBeNull();
    subject.rerender(draw(true));
    expect(showModal.mock.calls.length).toBeGreaterThan(count);
    subject.unmount();
    expect(attached.length).toBe(showModal.mock.calls.length);
    expect(attached.every(Boolean)).toBe(true);
  } finally {
    for (const [name, original] of [
      ['close', closed],
      ['showModal', opened],
    ] as const) {
      if (original) Object.defineProperty(proto, name, original);
      else Reflect.deleteProperty(proto, name);
    }
  }
});

it.each(['closed', 'detached'])('skips cleanup for a %s dialog', (state) => {
  const dialog = document.createElement('dialog');
  dialog.showModal = () => { dialog.open = true; };
  dialog.close = vi.fn();
  document.body.append(dialog);
  try {
    const cleanup = nativeDialogRef(dialog);
    if (state === 'closed') dialog.open = false;
    else dialog.remove();
    cleanup?.();
    expect(dialog.close).not.toHaveBeenCalled();
  } finally {
    dialog.remove();
  }
});

it('returns early without calling showModal for null, detached, or already-open dialogs', () => {
  expect(nativeDialogRef(null)).toBeUndefined();

  const detached = document.createElement('dialog');
  detached.showModal = vi.fn(() => {
    throw new DOMException('detached', 'InvalidStateError');
  });
  detached.close = vi.fn();
  expect(() => nativeDialogRef(detached)).not.toThrow();
  expect(nativeDialogRef(detached)).toBeUndefined();
  expect(detached.showModal).not.toHaveBeenCalled();

  const alreadyOpen = document.createElement('dialog');
  alreadyOpen.open = true;
  alreadyOpen.showModal = vi.fn(() => {
    throw new DOMException('already open', 'InvalidStateError');
  });
  alreadyOpen.close = vi.fn();
  document.body.append(alreadyOpen);
  try {
    const cleanup = nativeDialogRef(alreadyOpen);
    expect(cleanup).toBeUndefined();
    expect(alreadyOpen.showModal).not.toHaveBeenCalled();
    expect(alreadyOpen.open).toBe(true);
  } finally {
    alreadyOpen.remove();
  }
});
