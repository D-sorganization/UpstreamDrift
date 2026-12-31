import { cleanup } from '@testing-library/react';

export function installDialogMethods() {
  // jsdom does not implement the native modal methods.
  const proto = HTMLDialogElement.prototype;
  const added = (['showModal', 'close'] as const).filter(
    (name) => typeof proto[name] !== 'function',
  );
  for (const name of added) {
    proto[name] = function () {
      this.open = name === 'showModal';
    };
  }
  return () => {
    cleanup();
    for (const name of added) Reflect.deleteProperty(proto, name);
  };
}
