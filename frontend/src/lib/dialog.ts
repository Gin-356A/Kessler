/**
 * Opens a native `<dialog>` modally when supported, falling back cleanly for
 * test environments (such as JSDOM) that omit `HTMLDialogElement.showModal`.
 */
export function openModalDialog(dialog: HTMLDialogElement | null): void {
  if (!dialog) return;
  if (typeof dialog.showModal === 'function') {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute('open', '');
  }
}

/**
 * Closes a native `<dialog>` and clears its `open` state across browsers and
 * test DOM runtimes.
 */
export function closeModalDialog(dialog: HTMLDialogElement | null): void {
  if (!dialog) return;
  if (typeof dialog.close === 'function' && dialog.open) {
    dialog.close();
  }
  if (dialog.hasAttribute('open')) {
    dialog.removeAttribute('open');
  }
}

/**
 * Returns true when a click on `<dialog>` landed on its `::backdrop` outside the
 * dialog box rather than its internal padding or child elements.
 */
export function isDialogBackdropClick(
  dialog: HTMLDialogElement | null,
  e: { target: EventTarget | null; clientX: number; clientY: number },
): boolean {
  if (!dialog || e.target !== dialog) return false;
  const rect = dialog.getBoundingClientRect();
  if (rect.width === 0 && rect.height === 0) {
    return true;
  }
  return (
    e.clientX < rect.left ||
    e.clientX > rect.right ||
    e.clientY < rect.top ||
    e.clientY > rect.bottom
  );
}
