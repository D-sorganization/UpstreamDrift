import { StrictMode, useState } from 'react';
import { createPortal } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { nativeDialogRef } from '../src/utils/nativeDialogRef';
import { useModalA11y } from '../src/utils/useModalA11y';

export function Drawer() {
  const [open, setOpen] = useState(true);
  const [lesson, setLesson] = useState(false);
  const ref = useModalA11y(open, () => setOpen(false));
  if (!open) return null;
  return (
    <div role="dialog" aria-label="Controls" ref={ref}>
      <button onClick={() => setLesson(true)}>Lesson</button>
      {lesson && (
        <dialog
          ref={nativeDialogRef}
          onCancel={(event) => {
            event.preventDefault();
            setLesson(false);
          }}
        >
          <button onClick={() => setLesson(false)}>Done</button>
        </dialog>
      )}
      <details>
        <summary>More</summary>
        <button>Folded</button>
      </details>
    </div>
  );
}

function PortaledChild({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const ref = useModalA11y<HTMLDivElement>(open, onClose);
  if (!open) return null;
  return createPortal(
    <div ref={ref} role="dialog" aria-modal="true" aria-label="Portaled Child">
      <button onClick={onClose}>Child Done</button>
    </div>,
    document.body,
  );
}

function AuditHarness() {
  const [parentOpen, setParentOpen] = useState(false);
  const [portaledOpen, setPortaledOpen] = useState(false);
  const [plainNestedOpen, setPlainNestedOpen] = useState(false);
  const [nonModalOpen, setNonModalOpen] = useState(false);
  const [nestedAriaOpen, setNestedAriaOpen] = useState(false);
  const [preOpenedNative, setPreOpenedNative] = useState(false);
  const [detachedMounted, setDetachedMounted] = useState(false);
  const [openerState, setOpenerState] = useState<
    'normal' | 'removed' | 'disabled' | 'hidden' | 'inert'
  >('normal');

  const parentRef = useModalA11y<HTMLDivElement>(parentOpen, () =>
    setParentOpen(false),
  );

  return (
    <main>
      <button type="button">Fallback</button>
      {openerState !== 'removed' && (
        <button
          type="button"
          disabled={openerState === 'disabled'}
          hidden={openerState === 'hidden'}
          inert={openerState === 'inert'}
          onClick={() => setParentOpen(true)}
        >
          Open Controls
        </button>
      )}
      <button
        type="button"
        onClick={() => setPreOpenedNative(true)}
      >
        Mount Pre-Opened Native
      </button>
      <button
        type="button"
        onClick={() => {
          const detachedHost = document.createElement('div');
          createRoot(detachedHost).render(
            <StrictMode>
              <dialog ref={nativeDialogRef}>
                <button type="button">Detached</button>
              </dialog>
            </StrictMode>,
          );
          setDetachedMounted(true);
        }}
      >
        Mount Detached Native
      </button>
      {detachedMounted && <span data-testid="detached-ok">detached-ok</span>}
      {preOpenedNative && (
        <dialog open ref={nativeDialogRef} aria-label="Pre-opened">
          <button type="button">Already Open</button>
        </dialog>
      )}
      {parentOpen && (
        <div ref={parentRef} role="dialog" aria-modal="true" aria-label="Parent">
          <button type="button" onClick={() => setPortaledOpen(true)}>
            Open Portaled
          </button>
          <button type="button" onClick={() => setPlainNestedOpen(true)}>
            Open Plain Nested
          </button>
          <button type="button" onClick={() => setNonModalOpen(true)}>
            Show Open Native
          </button>
          <button type="button" onClick={() => setNestedAriaOpen(true)}>
            Show Aria Modal Child
          </button>
          <button type="button" onClick={() => setOpenerState('removed')}>
            Remove Opener
          </button>
          <button type="button" onClick={() => setOpenerState('disabled')}>
            Disable Opener
          </button>
          <button type="button" onClick={() => setOpenerState('hidden')}>
            Hide Opener
          </button>
          <button type="button" onClick={() => setOpenerState('inert')}>
            Inert Opener
          </button>
          <p data-testid="plain-text">Plain dialog copy</p>
          {plainNestedOpen && (
            <div role="dialog" aria-label="Plain Nested">
              <button
                type="button"
                onClick={() => setPlainNestedOpen(false)}
              >
                Plain Child Btn
              </button>
            </div>
          )}
          {nonModalOpen && (
            <dialog open aria-label="Nested Non-Modal">
              <button type="button">Nested Native Btn</button>
            </dialog>
          )}
          {nestedAriaOpen && (
            <div role="dialog" aria-modal="true" aria-label="Nested Aria">
              <button type="button">Nested Aria Btn</button>
            </div>
          )}
          <details>
            <summary>More</summary>
            <button type="button">Folded</button>
          </details>
          <PortaledChild
            open={portaledOpen}
            onClose={() => setPortaledOpen(false)}
          />
        </div>
      )}
    </main>
  );
}

function BreakpointDrawerHarness() {
  const [open, setOpen] = useState(false);
  const drawerRef = useModalA11y<HTMLElement>(open, () => setOpen(false));

  return (
    <main>
      <style>{`
        @media (min-width: 1024px) {
          .breakpoint-drawer-wrapper {
            display: none;
          }
        }
      `}</style>
      <button type="button" onClick={() => setOpen(true)}>
        Open Breakpoint Drawer
      </button>
      <button type="button">Page Stop 1</button>
      <button type="button">Page Stop 2</button>
      <button type="button">Page Stop 3</button>
      {open && (
        <div
          className="breakpoint-drawer-wrapper"
          role="dialog"
          aria-modal="true"
          aria-label="Breakpoint Drawer"
        >
          <aside ref={drawerRef}>
            <button type="button" onClick={() => setOpen(false)}>
              Close Drawer
            </button>
            <button type="button">Drawer Control</button>
          </aside>
        </div>
      )}
    </main>
  );
}

const mode = (window as { __MODAL_FIXTURE_MODE__?: string })
  .__MODAL_FIXTURE_MODE__;
createRoot(document.body.appendChild(document.createElement('div'))).render(
  <StrictMode>
    {mode === 'audit' ? (
      <AuditHarness />
    ) : mode === 'breakpoint' ? (
      <BreakpointDrawerHarness />
    ) : (
      <Drawer />
    )}
  </StrictMode>,
);
