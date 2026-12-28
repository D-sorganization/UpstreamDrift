import { useState } from 'react';
import type { Unit } from './series';

export type Order = 'left' | 'right' | 'unassigned';
interface Options {
  paired: boolean;
  order: Order;
  unit: Unit;
}

const defaults: Options = { paired: false, order: 'unassigned', unit: 'deg' };

/** Keep one clip's preferences outside the responsive results drawer. */
export function useAngleLayout(source: string | null) {
  const [saved, save] = useState({ source, options: defaults });
  const options = saved.source === source ? saved.options : defaults;
  function change(patch: Partial<Options>) {
    save((previous) => ({
      source,
      options: { ...(previous.source === source ? previous.options : defaults), ...patch },
    }));
  }
  return { ...options, change };
}

export type AngleLayout = ReturnType<typeof useAngleLayout>;
