import { afterAll, beforeAll } from 'vitest';

/** jsdom can expose HTMLDialogElement without the top-layer methods. */
export function installDialogStub() {
  const proto = HTMLDialogElement.prototype;
  const added = (['showModal', 'close'] as const).filter(
    (name) => typeof proto[name] !== 'function',
  );
  beforeAll(() => {
    for (const name of added)
      proto[name] = function () {
        this.open = name === 'showModal';
      };
  });
  afterAll(() => {
    for (const name of added) Reflect.deleteProperty(proto, name);
  });
}
