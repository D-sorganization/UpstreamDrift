/** One run of a contracted tool at a time: start, poll until settled, cancel (#17335). */

import { useEffect, useRef, useState } from "react";
import { ApiHttpError } from "@/api/fetch";
import { cancelToolRun, fetchToolRun, startToolRun, type ToolRun } from "@/api/toolRuns";

const POLL_INTERVAL_MS = 1000;

const IDLE = { run: null as ToolRun | null, error: null as unknown, active: false };

/** Resolves after the poll interval; never once `signal` aborts. */
const pause = (signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    if (signal.aborted) return;
    const timer = setTimeout(resolve, POLL_INTERVAL_MS);
    signal.addEventListener("abort", () => clearTimeout(timer), { once: true });
  });

export function useToolRun(toolId: string) {
  const [state, setState] = useState(IDLE);
  const current = useRef<AbortController | null>(null);
  useEffect(() => () => current.current?.abort(), []);

  const start = async (inputs: Record<string, unknown>) => {
    current.current?.abort();
    const { signal } = (current.current = new AbortController());
    setState({ ...IDLE, active: true });
    try {
      const started = await startToolRun(toolId, inputs, signal);
      const poll = () => fetchToolRun(toolId, started.run_id, signal);
      // A failed poll is tried once more before the page gives up on the run.
      for (let run = started; ; run = await poll().catch(() => pause(signal).then(poll))) {
        if (signal.aborted) return;
        if (run.input_digest !== started.input_digest) {
          throw new Error("The server answered with a run of other inputs, so it is not shown.");
        }
        const active = run.status === "pending" || run.status === "running";
        setState((previous) => ({ ...previous, run, active }));
        if (!active) return;
        await pause(signal);
      }
    } catch (error) {
      if (!signal.aborted) setState({ ...IDLE, error });
    }
  };

  const cancel = async () => {
    const controller = current.current;
    if (!controller || !state.run) return;
    try {
      const run = await cancelToolRun(toolId, state.run.run_id, controller.signal);
      if (controller.signal.aborted || run.status !== "cancelled") return;
      controller.abort();
      setState({ ...IDLE, run });
    } catch (error) {
      // 409: the run settled first, and polling reports how.
      if (controller.signal.aborted || (error instanceof ApiHttpError && error.status === 409)) return;
      setState((previous) => ({ ...previous, error }));
    }
  };

  return { ...state, start, cancel };
}
