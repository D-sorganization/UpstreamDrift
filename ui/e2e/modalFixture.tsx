import { useState } from 'react';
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
        <dialog ref={nativeDialogRef} onCancel={(event) => {
          event.preventDefault();
          setLesson(false);
        }}>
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

createRoot(document.body.appendChild(document.createElement('div'))).render(<Drawer />);
