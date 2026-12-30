/**
 * useModalA11y — keyboard accessibility for modal dialogs (issue #7438).
 *
 * Attach the returned ref to the dialog container. While `isOpen`:
 * - the modal is registered on a module-level stack with a single document-level
 *   keydown listener so only the topmost open modal handles Escape and Tab;
 * - the previously focused element is saved and restored on close when still
 *   reachable (connected, enabled, visible, not inert), otherwise focus moves
 *   to a defined fallback rather than stranding on `document.body`;
 * - focus moves into the dialog (first focusable element, else the container);
 * - Tab / Shift+Tab wrap at the edges (focus trap), excluding hidden, inert,
 *   closed-`<details>`, and nested-dialog controls.
 *
 * WCAG 2.1.1 (Keyboard) and 2.4.3 (Focus Order).
 */

import { useCallback, useEffect, useRef } from 'react';

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])';
const OPEN_DIALOG_SELECTOR =
  'dialog[open], [role="dialog"], [role="alertdialog"]';
const ANY_DIALOG_SELECTOR = 'dialog, [role="dialog"], [role="alertdialog"]';

interface ModalEntry {
  node: HTMLElement;
  onCloseRef: { current: () => void };
  getFocusable: () => HTMLElement[];
}

const modalStack: ModalEntry[] = [];

function getFirstDirectSummary(details: Element): Element | null {
  for (const child of Array.from(details.children)) {
    if (child.tagName === 'SUMMARY') {
      return child;
    }
  }
  return null;
}

function isDirectDetailsSummary(el: Element): boolean {
  const parent = el.parentElement;
  return (
    el.tagName === 'SUMMARY' &&
    parent?.tagName === 'DETAILS' &&
    getFirstDirectSummary(parent) === el
  );
}

function isInsideClosedDetails(el: Element): boolean {
  let current: Element | null = el;
  while (current) {
    const details: Element | null =
      current.parentElement?.closest('details:not([open])') ?? null;
    if (!details) {
      return false;
    }
    const firstSummary = getFirstDirectSummary(details);
    if (!firstSummary || !firstSummary.contains(el)) {
      return true;
    }
    current = details;
  }
  return false;
}

function isElementVisible(el: HTMLElement): boolean {
  if (typeof el.checkVisibility === 'function') {
    return el.checkVisibility({ visibilityProperty: true });
  }
  // Fallback when checkVisibility is unavailable (e.g. jsdom).
  const ownStyle = window.getComputedStyle(el);
  if (ownStyle.visibility === 'hidden' || ownStyle.visibility === 'collapse') {
    return false;
  }
  let cur: HTMLElement | null = el;
  while (cur) {
    if (window.getComputedStyle(cur).display === 'none') {
      return false;
    }
    cur = cur.parentElement;
  }
  return true;
}

function isHiddenOrInert(el: HTMLElement): boolean {
  return (
    !el.isConnected ||
    el.closest('[hidden], [inert], [aria-hidden="true"]') !== null ||
    isInsideClosedDetails(el) ||
    !isElementVisible(el)
  );
}

function isFocusableCandidate(el: HTMLElement, root: HTMLElement): boolean {
  const directSummary = isDirectDetailsSummary(el);
  if (directSummary) {
    if (el.hasAttribute('tabindex') && el.tabIndex < 0) {
      return false;
    }
  } else if (el.tabIndex < 0) {
    return false;
  }

  if (
    el.matches(':disabled, input[type="hidden"]') ||
    el.hasAttribute('disabled')
  ) {
    return false;
  }

  // Exclude controls belonging to any nested dialog (open or closed).
  const nearestDialog = el.closest(ANY_DIALOG_SELECTOR);
  if (
    nearestDialog !== null &&
    nearestDialog !== root &&
    root.contains(nearestDialog)
  ) {
    return false;
  }

  if (el.closest('dialog:not([open])') !== null) {
    return false;
  }

  return !isHiddenOrInert(el);
}

function getFocusableWithin(
  root: HTMLElement,
  exclude?: HTMLElement | null,
): HTMLElement[] {
  return Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
    (el) =>
      !(exclude && (el === exclude || exclude.contains(el))) &&
      isFocusableCandidate(el, root),
  );
}

function isRestorableTarget(
  el: HTMLElement | null,
  closingNode: HTMLElement | null,
): el is HTMLElement {
  if (
    !el ||
    el === document.body ||
    el === document.documentElement ||
    !el.isConnected
  ) {
    return false;
  }
  if (closingNode && (el === closingNode || closingNode.contains(el))) {
    return false;
  }
  if (
    el.matches(':disabled, input[type="hidden"]') ||
    el.hasAttribute('disabled')
  ) {
    return false;
  }
  if (el.closest('dialog:not([open])') !== null) {
    return false;
  }
  return !isHiddenOrInert(el);
}

function tryFocus(el: HTMLElement, allowProgrammatic = false): boolean {
  if (allowProgrammatic && el.tabIndex < 0 && !el.hasAttribute('tabindex')) {
    el.tabIndex = -1;
  }
  el.focus();
  return document.activeElement === el;
}

function focusControl(el: HTMLElement): void {
  el.focus();
  // jsdom does not treat native <summary> as focusable without a tabindex.
  if (
    document.activeElement !== el &&
    isDirectDetailsSummary(el) &&
    !el.hasAttribute('tabindex')
  ) {
    el.tabIndex = 0;
    el.focus();
  }
}

function restoreFocus(
  opener: HTMLElement | null,
  openerAncestors: HTMLElement[],
  closingNode: HTMLElement | null,
): void {
  if (isRestorableTarget(opener, closingNode) && tryFocus(opener)) {
    return;
  }

  // If another visible managed modal remains open underneath, return focus into it.
  for (let i = modalStack.length - 1; i >= 0; i -= 1) {
    const entry = modalStack[i];
    if (entry.node !== closingNode && !isHiddenOrInert(entry.node)) {
      const parentFocusable = entry.getFocusable();
      if (parentFocusable.length > 0 && tryFocus(parentFocusable[0])) {
        return;
      }
      if (tryFocus(entry.node, true)) {
        return;
      }
    }
  }

  // Only search document-level fallbacks when an opener existed and became unreachable.
  const hadOpener =
    opener !== null &&
    opener !== document.body &&
    opener !== document.documentElement;
  if (!hadOpener) {
    return;
  }

  for (const ancestor of openerAncestors) {
    if (
      !ancestor.isConnected ||
      (closingNode && (ancestor === closingNode || closingNode.contains(ancestor))) ||
      isHiddenOrInert(ancestor)
    ) {
      continue;
    }
    const candidates = getFocusableWithin(ancestor, closingNode);
    for (const candidate of candidates) {
      if (tryFocus(candidate)) {
        return;
      }
    }
  }

  const main = document.querySelector<HTMLElement>('main, [role="main"]');
  if (
    main &&
    !(closingNode && (main === closingNode || closingNode.contains(main))) &&
    !isHiddenOrInert(main)
  ) {
    const mainCandidates = getFocusableWithin(main, closingNode);
    for (const candidate of mainCandidates) {
      if (tryFocus(candidate)) {
        return;
      }
    }
    if (tryFocus(main, true)) {
      return;
    }
  }

  for (const candidate of getFocusableWithin(document.body, closingNode)) {
    if (tryFocus(candidate)) {
      return;
    }
  }

  for (const ancestor of openerAncestors) {
    if (
      ancestor.isConnected &&
      !(closingNode && (ancestor === closingNode || closingNode.contains(ancestor))) &&
      !isHiddenOrInert(ancestor) &&
      tryFocus(ancestor, true)
    ) {
      return;
    }
  }
}

function getTopActiveModal(): ModalEntry | null {
  for (let i = modalStack.length - 1; i >= 0; i -= 1) {
    const entry = modalStack[i];
    if (!isHiddenOrInert(entry.node)) {
      return entry;
    }
  }
  return null;
}

function isManagedDialog(el: Element): boolean {
  return modalStack.some(
    (entry) =>
      !isHiddenOrInert(entry.node) &&
      (entry.node === el || el.contains(entry.node)),
  );
}

function isTopLayerModal(el: Element): boolean {
  try {
    return el.matches(':modal');
  } catch {
    return false;
  }
}

function hasUnmanagedOpenDialogAbove(target: EventTarget | null): boolean {
  if (target instanceof Element) {
    const targetDialog = target.closest(OPEN_DIALOG_SELECTOR);
    if (targetDialog && !isManagedDialog(targetDialog)) {
      return true;
    }
  }

  for (const dialog of Array.from(document.querySelectorAll('dialog[open]'))) {
    if (!isManagedDialog(dialog) && isTopLayerModal(dialog)) {
      return true;
    }
  }

  return false;
}

function handleDocumentKeyDown(e: KeyboardEvent): void {
  if (e.defaultPrevented || modalStack.length === 0) {
    return;
  }

  const top = getTopActiveModal();
  if (!top || hasUnmanagedOpenDialogAbove(e.target)) {
    return;
  }

  if (e.key === 'Escape') {
    e.preventDefault();
    e.stopPropagation();
    top.onCloseRef.current();
    return;
  }

  if (e.key !== 'Tab') {
    return;
  }

  const focusable = top.getFocusable();
  if (focusable.length === 0) {
    e.preventDefault();
    return;
  }

  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  const active = document.activeElement;
  const inside = active !== null && top.node.contains(active);

  if (e.shiftKey && (active === first || !inside)) {
    e.preventDefault();
    focusControl(last);
  } else if (!e.shiftKey && (active === last || !inside)) {
    e.preventDefault();
    focusControl(first);
  }
}

function registerModal(entry: ModalEntry): void {
  if (modalStack.length === 0) {
    document.addEventListener('keydown', handleDocumentKeyDown);
  }
  modalStack.push(entry);
}

function unregisterModal(entry: ModalEntry): void {
  const index = modalStack.lastIndexOf(entry);
  if (index !== -1) {
    modalStack.splice(index, 1);
  }
  if (modalStack.length === 0) {
    document.removeEventListener('keydown', handleDocumentKeyDown);
  }
}

export function useModalA11y<T extends HTMLElement = HTMLDivElement>(
  isOpen: boolean,
  onClose: () => void,
) {
  const containerRef = useRef<T | null>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  const getFocusable = useCallback((): HTMLElement[] => {
    const root = containerRef.current;
    if (!root) {
      return [];
    }
    return getFocusableWithin(root);
  }, []);

  // Register on the modal stack, move focus into the dialog, and restore on close.
  useEffect(() => {
    const node = containerRef.current;
    if (!isOpen || !node) {
      return;
    }

    const active = document.activeElement as HTMLElement | null;
    const opener = active && !node.contains(active) ? active : null;
    const openerAncestors: HTMLElement[] = [];
    for (
      let cur = opener?.parentElement ?? null;
      cur && cur !== document.body && cur !== document.documentElement;
      cur = cur.parentElement
    ) {
      openerAncestors.push(cur);
    }

    const entry: ModalEntry = { node, onCloseRef, getFocusable };
    registerModal(entry);

    if (!isHiddenOrInert(node)) {
      const focusable = getFocusable();
      if (focusable.length > 0) {
        focusControl(focusable[0]);
      } else {
        node.tabIndex = -1;
        node.focus();
      }
    }

    return () => {
      unregisterModal(entry);
      restoreFocus(opener, openerAncestors, node);
    };
  }, [isOpen, getFocusable]);

  return containerRef;
}
