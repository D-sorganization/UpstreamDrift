/**
 * Client for runs of a contracted tool (#17335, epic #17252). As in
 * `toolContract.ts`, a run document this client does not know is refused.
 */

import { ApiHttpError, apiFetchParsed } from "./fetch";
import type { ToolInputsRequest, ToolRunStatus } from "./generated/types";
import { fail, isRecord } from "./schemas";
import { oneOf, record, text } from "./toolContract";

const STATUSES = ["pending", "running", "completed", "failed", "cancelled"] as const;
const TEXTS = ["run_id", "tool_id", "input_digest"] as const;

export type ToolRun = ToolRunStatus;
export type InputError = { field: string; message: string };

/** Validate a served run; throws a ResponseValidationError naming the bad member. */
export function parseToolRun(raw: unknown): ToolRun {
  const run = record(raw, "tool run", [...TEXTS, "status", "progress_percent", "error", "results"]);
  for (const key of TEXTS) text(run[key], key);
  oneOf(run.status, STATUSES, "status");
  if (!Number.isFinite(run.progress_percent)) fail("progress_percent must be a finite number");
  if (run.error !== null && typeof run.error !== "string") fail("error must be a string or null");
  if (run.results !== null) record(run.results, "results");
  return run as unknown as ToolRun;
}

async function request(toolId: string, runId: string | null, tail: string, init: RequestInit): Promise<ToolRun> {
  const id = runId === null ? "" : `/${encodeURIComponent(runId)}`;
  const path = `/api/v1/tool-contracts/${encodeURIComponent(toolId)}/runs${id}${tail}`;
  const run = await apiFetchParsed(path, parseToolRun, init);
  if (run.tool_id !== toolId) fail(`expected a run of "${toolId}" but received one of "${run.tool_id}"`);
  if (runId !== null && run.run_id !== runId) fail(`expected run "${runId}" but received "${run.run_id}"`);
  return run;
}

export function startToolRun(toolId: string, inputs: Record<string, unknown>, signal?: AbortSignal) {
  const body = { inputs } as ToolInputsRequest;
  return request(toolId, null, "", { method: "POST", body: JSON.stringify(body), signal });
}

export function fetchToolRun(toolId: string, runId: string, signal?: AbortSignal) {
  return request(toolId, runId, "", { signal });
}

export function cancelToolRun(toolId: string, runId: string, signal?: AbortSignal) {
  return request(toolId, runId, "/cancel", { method: "POST", signal });
}

const isInputError = (item: unknown): item is InputError =>
  isRecord(item) && typeof item.field === "string" && typeof item.message === "string";

/** The refused inputs when `error` is an `invalid_tool_inputs` refusal, else null. */
export function inputErrors(error: unknown): InputError[] | null {
  if (!(error instanceof ApiHttpError) || error.status !== 422 || !isRecord(error.detail)) return null;
  const { code, errors } = error.detail;
  if (code !== "invalid_tool_inputs" || !Array.isArray(errors)) return null;
  return errors.every(isInputError) ? errors : null;
}
