/**
 * Pure WebSocket chat protocol state helpers and Design-by-Contract validators
 * for ChatPanel (#17307).
 *
 * Kept React-free so protocol state transitions, session-resume resolution,
 * tool-call state machines, and typed host-context validation are reusable and
 * directly unit-testable (LOD / DRY / DbC).
 */

export const CHAT_SESSION_STORAGE_KEY = 'upstreamdrift.chat.sessionId';

const SESSION_ID_RE = /^[A-Za-z0-9._-]{1,128}$/;
const MAX_HOST_CONTEXT_FIELD_LEN = 256;

export type ChatRole = 'user' | 'assistant' | 'system' | 'tool';

export type ToolStatus = 'running' | 'done' | 'failed' | 'interrupted';

export type SessionLifecycleState = 'new' | 'resumed' | 'restarted';

export interface ChatToolCall {
  name: string;
  status: ToolStatus;
  callId?: string;
}

export interface ChatHostContext {
  active_tile_id?: string;
  selected_run_id?: string;
  current_pose_ref?: string;
}

export interface SessionInfoResolution {
  sessionId: string;
  outcome: SessionLifecycleState;
}

export interface ToolMessageLike {
  id: string;
  role: ChatRole;
  content: string;
  tool?: ChatToolCall;
}

/**
 * Validate a persisted or wire session identifier.
 *
 * Precondition: rejects non-strings (bool/number/NaN/Infinity), empty values,
 * the sentinel ``'new'``, whitespace, and path separators.
 */
export function isValidSessionId(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  const trimmed = value.trim();
  if (trimmed.length === 0 || trimmed !== value || trimmed === 'new') {
    return false;
  }
  return SESSION_ID_RE.test(trimmed);
}

/** Safely read a valid stored session id from localStorage (returns null on miss/error). */
export function readStoredSessionId(
  storageKey: string | null = CHAT_SESSION_STORAGE_KEY,
): string | null {
  if (!storageKey) return null;
  try {
    const raw = window.localStorage.getItem(storageKey);
    return isValidSessionId(raw) ? raw : null;
  } catch {
    return null;
  }
}

/** Safely persist a valid session id to localStorage (no-op if disabled or unavailable). */
export function writeStoredSessionId(
  sessionId: string,
  storageKey: string | null = CHAT_SESSION_STORAGE_KEY,
): void {
  if (!storageKey || !isValidSessionId(sessionId)) return;
  try {
    window.localStorage.setItem(storageKey, sessionId);
  } catch {
    // Private browsing or quota errors must not break chat messaging.
  }
}

/**
 * Validate and compact typed host context (#17307).
 *
 * Preconditions (DbC):
 *   - ``raw`` is undefined/null or a plain object whose defined fields are strings.
 *   - Rejects non-string defined values (bool, number, NaN, Infinity, object) with TypeError.
 * Postcondition:
 *   - Returns undefined when no fields are populated; absent optional fields are omitted
 *     rather than fabricated.
 */
export function sanitizeHostContext(
  raw?: ChatHostContext | null,
): ChatHostContext | undefined {
  if (raw == null) return undefined;
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new TypeError('hostContext must be a plain object');
  }

  const out: ChatHostContext = {};
  const fields: ReadonlyArray<keyof ChatHostContext> = [
    'active_tile_id',
    'selected_run_id',
    'current_pose_ref',
  ];

  for (const field of fields) {
    const val: unknown = raw[field];
    if (val === undefined || val === null) continue;
    if (typeof val !== 'string') {
      throw new TypeError(`hostContext.${field} must be a string`);
    }
    const trimmed = val.trim();
    if (!trimmed) continue;
    if (trimmed.length > MAX_HOST_CONTEXT_FIELD_LEN) {
      throw new RangeError(
        `hostContext.${field} exceeds ${MAX_HOST_CONTEXT_FIELD_LEN} characters`,
      );
    }
    out[field] = trimmed;
  }

  return Object.keys(out).length > 0 ? out : undefined;
}

/**
 * Resolve a server ``session_info`` frame against the requested session id.
 *
 * Postcondition:
 *   - Returns null when ``session_id`` is missing/invalid.
 *   - Reports ``restarted`` when a stored session was requested and the server
 *     either signaled ``resumed: false`` or minted a different session id.
 *   - Reports ``resumed`` when a stored session matched (and was not refused).
 */
export function resolveSessionInfo(
  requestedSessionId: string | null,
  payload: { session_id?: unknown; resumed?: unknown },
): SessionInfoResolution | null {
  if (!isValidSessionId(payload.session_id)) return null;
  const sessionId = payload.session_id;

  if (requestedSessionId === null) {
    return {
      sessionId,
      outcome: payload.resumed === true ? 'resumed' : 'new',
    };
  }

  if (payload.resumed === false || sessionId !== requestedSessionId) {
    return { sessionId, outcome: 'restarted' };
  }
  return { sessionId, outcome: 'resumed' };
}

/**
 * Apply a terminal tool frame (``tool_call_result`` / ``tool_result`` / ``tool_error``).
 *
 * Matches by ``callId`` first when provided, falling back to the oldest running
 * call with the same tool name. Unknown call ids or late frames after ``complete``
 * append a terminal tool entry visibly without crashing or leaving a spinner running.
 */
export function applyToolResult<T extends ToolMessageLike>(
  messages: T[],
  name: string,
  status: ToolStatus,
  detail: string,
  makeMessage: (tool: ChatToolCall, detail: string) => T,
  callId?: string,
): T[] {
  let idx = -1;
  if (callId) {
    idx = messages.findIndex(
      (m) => m.tool?.status === 'running' && m.tool.callId === callId,
    );
  }
  if (idx < 0 && !callId) {
    idx = messages.findIndex(
      (m) => m.tool?.status === 'running' && m.tool.name === name,
    );
  }
  const tool: ChatToolCall = callId ? { name, status, callId } : { name, status };
  if (idx < 0) {
    return [...messages, makeMessage(tool, detail)];
  }
  return messages.map((m, i) => (i === idx ? { ...m, content: detail, tool } : m));
}
