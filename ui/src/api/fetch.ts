/**
 * Shared fetch helper — issue #6642 F8
 *
 * Provides a single, typed wrapper around `window.fetch` that:
 *  - Builds the full URL via `getApiBase()` so Tauri and browser builds
 *    both resolve to the right origin (fixes #6637 independently here too).
 *  - Throws a descriptive `Error` on non-2xx responses, extracting the
 *    `detail` field (or its `message`) from FastAPI JSON error bodies.
 *  - Returns the parsed JSON body typed as `T`.
 *
 * Usage:
 *   const engines = await apiFetch<EngineStatus[]>('/api/engines');
 *   const result  = await apiFetch<GenerateResult>('/api/dataset/generate', {
 *     method: 'POST',
 *     body: JSON.stringify(params),
 *   });
 */

import { getApiBase } from './backend';
import { launcherFetch } from './launcherFetch';

/**
 * Default request timeout (issue #8080).
 *
 * `window.fetch` has no timeout of its own: if the API accepts the connection
 * but never answers, the promise never settles and any caller awaiting it stays
 * in its loading state forever. Motion Capture sat on "Loading sources..."
 * indefinitely for exactly this reason. Every `apiFetch` call now aborts rather
 * than hanging, so callers always reach a terminal state they can render.
 */
export const DEFAULT_TIMEOUT_MS = 15_000;

/** HTTP failure with its status preserved for callers with endpoint semantics. */
export class ApiHttpError extends Error {
  /** `detail` is the untrusted `detail` member of the error body, if any. */
  constructor(readonly status: number, message: string, readonly detail?: unknown) {
    super(message);
    this.name = 'ApiHttpError';
  }
}

/** Categories of `ApiError`; each maps to user copy in `describeApiError`. */
export type ApiErrorKind = 'unexpected-response';

/**
 * Typed API failure (#14256). `unexpected-response` means the server answered
 * with something other than JSON, typically the SPA's `index.html` after a 404
 * or a dev-proxy miss, so callers never surface a raw `SyntaxError`.
 */
export class ApiError extends Error {
  constructor(
    readonly kind: ApiErrorKind,
    readonly status: number,
    readonly url: string,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

/**
 * Plain-language message for a failed API call, in one place (#14256).
 *
 * @param err - Whatever the call rejected with
 * @param service - User-facing service name, e.g. "Simulator"
 * @param fallback - Copy for a rejection that carries no message
 * @returns Copy safe to show to a user; never a parser error
 */
export function describeApiError(err: unknown, service: string, fallback: string): string {
  if (err instanceof ApiError && err.kind === 'unexpected-response') {
    return `${service} API not reachable`;
  }
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

/**
 * Parse a successful response body as JSON, rejecting anything else with an
 * `ApiError` instead of a `SyntaxError` (#14256). An HTML content-type is
 * rejected without parsing; any other body is parsed, because a missing or
 * generic content-type (`text/plain` from `new Response(json)`) can still
 * carry valid JSON.
 */
async function readJson<T>(response: Response, url: string): Promise<T> {
  const contentType = response.headers?.get('content-type') ?? '';
  const unexpected = (received: string) =>
    new ApiError(
      'unexpected-response',
      response.status,
      url,
      `Expected JSON from ${url} but received ${received} (HTTP ${response.status})`,
    );
  if (/\btext\/html\b/i.test(contentType)) {
    throw unexpected(contentType);
  }
  try {
    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof SyntaxError) throw unexpected('a body that is not JSON');
    throw err;
  }
}

/** Options accepted by `apiFetch` on top of the standard `RequestInit`. */
export interface ApiFetchInit extends RequestInit {
  /** Abort after this many ms. Defaults to `DEFAULT_TIMEOUT_MS`; 0 disables. */
  timeoutMs?: number;
}

/**
 * Build the AbortSignal for a request, combining any caller-supplied signal
 * with the timeout.
 *
 * @param timeoutMs - Timeout in ms; 0 or negative disables the timeout.
 * @param callerSignal - A signal the caller wants to keep honouring.
 * @returns The signal to pass to `fetch`, or undefined when neither applies.
 */
function buildSignal(
  timeoutMs: number,
  callerSignal: AbortSignal | null | undefined,
): AbortSignal | undefined {
  if (timeoutMs <= 0) {
    return callerSignal ?? undefined;
  }
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  if (!callerSignal) {
    return timeoutSignal;
  }
  // `AbortSignal.any` is available in every browser the app targets; fall back
  // to the timeout alone if a test environment lacks it.
  if (typeof AbortSignal.any === 'function') {
    return AbortSignal.any([callerSignal, timeoutSignal]);
  }
  return timeoutSignal;
}

/**
 * The human-readable message of a FastAPI `detail`: the string itself, or the
 * `message` of a structured `{code, message}` refusal (#9545); else undefined.
 */
function detailMessage(detail: unknown): string | undefined {
  if (typeof detail === 'string') return detail;
  if (detail !== null && typeof detail === 'object') {
    const message = (detail as Record<string, unknown>).message;
    if (typeof message === 'string') return message;
  }
  return undefined;
}

/**
 * apiFetch<T> — typed HTTP helper with consistent error handling.
 *
 * @param path - API path starting with `/`, e.g. `/api/engines`
 * @param init - Optional `RequestInit` options plus `timeoutMs` (#8080)
 * @returns Parsed JSON body typed as `T`
 * @throws Error with a human-readable message on HTTP, network, or timeout
 *   errors, and `ApiError` (kind `unexpected-response`) when a successful
 *   response is not JSON (#14256). A timeout message always contains the word "timed out" so callers
 *   can distinguish it from a refused connection.
 */
export async function apiFetch<T>(
  path: string,
  init?: ApiFetchInit,
): Promise<T> {
  return (await apiFetchWithHeaders<T>(path, init)).data;
}

/**
 * apiFetchWithHeaders — `apiFetch` that also returns the response headers,
 * for endpoints that report metadata such as a paging cursor in a header
 * (issue #8941: `X-Analysis-Next-Since`). Same errors as `apiFetch`.
 *
 * @returns The parsed JSON body and the response headers (undefined only
 *   when a test double omits them)
 */
export async function apiFetchWithHeaders<T>(
  path: string,
  init?: ApiFetchInit,
): Promise<{ data: T; headers: Headers | undefined }> {
  const url = `${getApiBase()}${path}`;
  const { timeoutMs = DEFAULT_TIMEOUT_MS, ...requestInit } = init ?? {};

  const mergedInit: RequestInit = {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...requestInit,
    signal: buildSignal(timeoutMs, requestInit.signal),
  };

  let response: Response;
  try {
    response = await launcherFetch(url, mergedInit);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'TimeoutError') {
      throw new Error(`Request timed out after ${timeoutMs}ms — ${path}`);
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(`Request aborted — ${path}`);
    }
    // Network-level error (no response at all)
    throw new Error(
      err instanceof Error ? err.message : `Network error for ${path}`,
    );
  }

  if (!response.ok) {
    // Attempt to extract a FastAPI-style `detail` field
    let detail: string | undefined;
    let refusal: unknown;
    try {
      const body = (await response.json()) as Record<string, unknown>;
      refusal = body.detail;
      detail = detailMessage(refusal);
    } catch {
      // Body was not valid JSON — that's fine, fall through to generic message
    }
    throw new ApiHttpError(
      response.status,
      detail ?? `HTTP ${response.status} ${response.statusText} — ${path}`,
      refusal,
    );
  }

  const data = await readJson<T>(response, url);
  return { data, headers: response.headers };
}

/**
 * apiFetchParsed — `apiFetch` plus runtime validation of the response body
 * (issue #7165).
 *
 * `apiFetch<T>` only asserts the response type at compile time; a backend on a
 * different version can return a malformed shape that is stored as-is and later
 * crashes deep in a component render. This wrapper runs the body through a
 * caller-supplied `parse` function so an invalid payload surfaces as a thrown
 * error (which hooks turn into their `error` state) rather than a render-time
 * `TypeError`.
 *
 * @param path - API path starting with `/`
 * @param parse - Validator that returns the parsed value or throws on a bad shape
 * @param init - Optional `RequestInit`
 * @returns The validated value
 * @throws Error on HTTP/network failure or when `parse` rejects the body
 */
export async function apiFetchParsed<T>(
  path: string,
  parse: (raw: unknown) => T,
  init?: RequestInit,
): Promise<T> {
  const raw = await apiFetch<unknown>(path, init);
  return parse(raw);
}

/**
 * apiFetchForm — same as apiFetch but for multipart/form-data uploads.
 *
 * Do NOT set Content-Type header; the browser sets it with the boundary.
 *
 * @param path - API path
 * @param formData - FormData payload
 * @returns Parsed JSON body typed as `T`
 */
export async function apiFetchForm<T>(
  path: string,
  formData: FormData,
  init?: ApiFetchInit,
): Promise<T> {
  const url = `${getApiBase()}${path}`;
  const { timeoutMs = DEFAULT_TIMEOUT_MS, ...requestInit } = init ?? {};

  const mergedInit: RequestInit = {
    method: 'POST',
    body: formData,
    ...requestInit,
    signal: buildSignal(timeoutMs, requestInit.signal),
  };

  let response: Response;
  try {
    response = await launcherFetch(url, mergedInit);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'TimeoutError') {
      throw new Error(`Request timed out after ${timeoutMs}ms — ${path}`);
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(`Request aborted — ${path}`);
    }
    throw new Error(
      err instanceof Error ? err.message : `Network error for ${path}`,
    );
  }

  if (!response.ok) {
    let detail: string | undefined;
    try {
      const body = (await response.json()) as Record<string, unknown>;
      detail = detailMessage(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail ?? `HTTP ${response.status} ${response.statusText} — ${path}`);
  }

  return readJson<T>(response, url);
}

/**
 * apiFetchBlob — same as apiFetch but for blob downloads.
 *
 * @param path - API path
 * @param init - Optional RequestInit
 * @returns The Blob object
 */
export async function apiFetchBlob(
  path: string,
  init?: ApiFetchInit,
): Promise<Blob> {
  const url = `${getApiBase()}${path}`;
  const { timeoutMs = DEFAULT_TIMEOUT_MS, ...requestInit } = init ?? {};

  const mergedInit: RequestInit = {
    ...requestInit,
    signal: buildSignal(timeoutMs, requestInit.signal),
  };

  let response: Response;
  try {
    response = await launcherFetch(url, mergedInit);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'TimeoutError') {
      throw new Error(`Request timed out after ${timeoutMs}ms — ${path}`);
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(`Request aborted — ${path}`);
    }
    throw new Error(
      err instanceof Error ? err.message : `Network error for ${path}`,
    );
  }

  if (!response.ok) {
    let detail: string | undefined;
    try {
      const body = (await response.json()) as Record<string, unknown>;
      detail = detailMessage(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail ?? `HTTP ${response.status} ${response.statusText} — ${path}`);
  }

  return response.blob();
}
