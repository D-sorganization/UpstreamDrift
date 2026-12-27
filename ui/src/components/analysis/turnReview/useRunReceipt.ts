import { useLayoutEffect, useRef, useState } from 'react';
import { fetchMatchedSwingReceipt } from '@/api/matchedSwings';

type State = {
  id: string;
  receiptError: string | null;
  pending: boolean;
};

/** Scope both the turn view and raw JSON to the selected ledger run. */
export function useRunReceipt(
  runId: string | undefined,
  cached: Record<string, unknown> | null,
  store: (receipt: Record<string, unknown>) => void,
) {
  const [state, setState] = useState<State | null>(null);
  const latest = useRef(0);
  if (state && state.id !== runId) setState(null);
  const current = state?.id === runId ? state : null;
  // Leaving a run invalidates in-flight work even if the next run was cached.
  useLayoutEffect(
    () => () => {
      latest.current += 1;
    },
    [runId],
  );

  async function load() {
    if (!runId || current?.pending) return;
    const token = ++latest.current;
    const base = { id: runId, receiptError: null };
    setState({ ...base, pending: true });
    try {
      const receiptJson = await fetchMatchedSwingReceipt(runId);
      if (token !== latest.current) return;
      if (receiptJson.id !== runId) throw new Error('Receipt does not match the selected run.');
      store(receiptJson);
      setState({ ...base, pending: false });
    } catch (error) {
      if (token !== latest.current) return;
      setState({
        ...base,
        pending: false,
        receiptError: error instanceof Error ? error.message : 'Failed to load receipt',
      });
    }
  }
  return {
    receiptJson: cached?.id === runId ? cached : null,
    receiptError: current?.receiptError,
    pending: current?.pending ?? false,
    load,
  };
}
