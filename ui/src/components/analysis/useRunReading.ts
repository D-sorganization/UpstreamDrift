import { useEffect, useMemo, useState } from 'react';

type Loader<T> = (signal: AbortSignal) => Promise<T>;
type Result<T> = { data: T; error: null } | { data: null; error: string };
interface Request<T> {
  runId: string | null;
  load: Loader<T>;
  attempt: number;
}

/** A fresh identity on every selection or retry, including A → B → A. */
export function useRunReading<T extends { run_id?: string | null }>(
  runId: string | null,
  load: Loader<T>,
) {
  const [attempt, retry] = useState(0);
  const request = useMemo(() => ({ runId, load, attempt }), [runId, load, attempt]);
  const [settled, settle] = useState<{ request: Request<T>; result: Result<T> } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    async function read() {
      try {
        const data = await request.load(signal);
        if (signal.aborted) return;
        if (request.runId !== null && data.run_id !== request.runId) {
          throw new Error('The response does not identify the selected run.');
        }
        settle({ request, result: { data, error: null } });
      } catch (error) {
        if (signal.aborted) return;
        const message = error instanceof Error ? error.message : String(error);
        settle({ request, result: { data: null, error: message || 'Request failed' } });
      }
    }
    void read();
    return () => controller.abort();
  }, [request]);

  // Match during render. Waiting for effect cleanup could expose the previous card.
  const current = settled?.request === request ? settled.result : null;
  return {
    data: current?.data ?? null,
    error: current?.error ?? null,
    retry: () => retry((n) => n + 1),
  };
}
