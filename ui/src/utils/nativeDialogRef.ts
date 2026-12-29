/**
 * React 19 ref for a conditionally mounted native modal. The ref detaches
 * before DOM removal even if the owning component itself stays mounted.
 * Closing a connected dialog lets the browser restore focus to the opener.
 * The caller handles cancellation and owns the render condition.
 */
export function nativeDialogRef(dialog: HTMLDialogElement | null) {
  if (!dialog || !dialog.isConnected || dialog.open) return;
  dialog.showModal();
  return () => {
    if (dialog.isConnected && dialog.open) dialog.close();
  };
}
