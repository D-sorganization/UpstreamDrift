import { useRef, useState } from 'react';
import { fetchMatchedSwingReceipt } from '@/api/matchedSwings';

type State = {
  id: string;
  receiptJson: Record<string, unknown> | null;
  receiptError: string | null;
  pending: boolean;
};

/** Scope both the turn view and raw JSON to the selected ledger run. */
export function useRunReceipt(runId: string | undefined) {
  const [state, setState] = useState<State | null>(null);
  const latest = useRef(0);
  const current = state?.id === runId ? state : null;

  async function load() {
    if (!runId || current?.pending) return;
    const token = ++latest.current;
    const base = { id: runId, receiptError: null, receiptJson: null };
    setState({ ...base, pending: true });
    try {
      const receiptJson = await fetchMatchedSwingReceipt(runId);
      if (token !== latest.current) return;
      if (receiptJson.id !== runId) throw new Error('Receipt does not match the selected run.');
      setState({ ...base, pending: false, receiptJson });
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
    receiptJson: current?.receiptJson,
    receiptError: current?.receiptError,
    pending: current?.pending ?? false,
    load,
  };
}
