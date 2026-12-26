/**
 * ChatPanel protocol coverage for issue #17307: tool frames render and
 * an attachment never goes out without a message.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, fireEvent, waitFor, act, cleanup } from '@testing-library/react';
import { screen } from '@testing-library/dom';
import { ChatPanel } from './ChatPanel';
import {
  isValidSessionId,
  resolveSessionInfo,
  sanitizeHostContext,
} from './chatProtocol';

class FakeSocket {
  static OPEN = 1;
  static instances: FakeSocket[] = [];

  url: string;
  readyState = 0;
  sent: Array<Record<string, unknown>> = [];
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    FakeSocket.instances.push(this);
    setTimeout(() => {
      this.readyState = FakeSocket.OPEN;
      this.onopen?.(new Event('open'));
    }, 0);
  }

  send(data: string) {
    this.sent.push(JSON.parse(data) as Record<string, unknown>);
  }

  close() {
    this.readyState = 3;
    this.onclose?.(new CloseEvent('close'));
  }

  emit(...payloads: unknown[]) {
    act(() => {
      for (const payload of payloads) {
        this.onmessage?.(
          new MessageEvent('message', { data: JSON.stringify(payload) }),
        );
      }
    });
  }
}

async function openSocket(): Promise<FakeSocket> {
  await waitFor(() =>
    expect(FakeSocket.instances[0]?.readyState).toBe(FakeSocket.OPEN),
  );
  return FakeSocket.instances[0];
}

function sendText(text: string) {
  fireEvent.change(screen.getByTestId('chat-input'), { target: { value: text } });
  fireEvent.click(screen.getByTestId('chat-send'));
}

beforeEach(() => {
  FakeSocket.instances = [];
  window.localStorage.clear();
  vi.stubGlobal('WebSocket', FakeSocket);
});

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllGlobals();
});

describe('ChatPanel — tool frames (#17307)', () => {
  it('renders a tool call and its result between the surrounding text', async () => {
    render(<ChatPanel />);
    const socket = await openSocket();
    sendText('go');

    socket.emit(
      { type: 'chunk', content: 'before' },
      { type: 'tool_call_started', tool: 'run_sim' },
    );
    expect(screen.getByTestId('chat-bubble-tool')).toHaveTextContent(/run_sim.*running/);

    socket.emit(
      { type: 'tool_call_result', tool: 'run_sim', detail: 'peak 42' },
      { type: 'chunk', content: 'after' },
      { type: 'complete', session_id: 's' },
    );
    const tool = screen.getByTestId('chat-bubble-tool');
    expect(tool).toHaveTextContent(/run_sim.*done/);
    expect(tool).toHaveTextContent('peak 42');
    expect(screen.getByTestId('chat-messages').textContent).toMatch(
      /before.*run_sim.*after/,
    );
  });

  it.each(['tool_error', 'tool_call_error'])('renders %s as a failure', async (type) => {
    render(<ChatPanel />);
    const socket = await openSocket();
    socket.emit(
      { type: 'tool_call_started', tool: 'run_sim' },
      { type, tool: 'run_sim', detail: 'no engine' },
    );
    const tool = screen.getByTestId('chat-bubble-tool');
    expect(tool).toHaveTextContent(/run_sim.*failed/);
    expect(tool).toHaveTextContent('no engine');
  });

  it('retry after a tool call replays the turn and drops all of its output', async () => {
    render(<ChatPanel />);
    const socket = await openSocket();
    sendText('go');
    socket.emit(
      { type: 'chunk', content: 'before' },
      { type: 'tool_call_started', tool: 'run_sim' },
      { type: 'tool_call_result', tool: 'run_sim', detail: 'ok' },
      { type: 'chunk', content: 'after' },
      { type: 'complete', session_id: 's' },
    );
    const retries = screen.getAllByTestId('chat-retry');
    fireEvent.click(retries[retries.length - 1]);
    expect(socket.sent[1]).toMatchObject({ action: 'send', message: 'go' });
    expect(screen.queryByText('before')).not.toBeInTheDocument();
    expect(screen.queryByTestId('chat-bubble-tool')).not.toBeInTheDocument();
    expect(screen.getByText('go')).toBeInTheDocument();
  });
});

describe('ChatPanel — attachment-only messages (#17307)', () => {
  it('needs text before sending, because the server rejects an empty message', async () => {
    render(<ChatPanel />);
    await openSocket();
    fireEvent.change(screen.getByTestId('chat-file-input'), {
      target: { files: [new File(['x'], 'a.txt', { type: 'text/plain' })] },
    });
    await screen.findByTestId('chat-attachments');
    expect(screen.getByTestId('chat-send')).toBeDisabled();
  });

  it('shows server attachment refusal reason visibly without dropping it silently', async () => {
    render(<ChatPanel />);
    const socket = await openSocket();
    fireEvent.change(screen.getByTestId('chat-file-input'), {
      target: { files: [new File(['x'], 'a.txt', { type: 'text/plain' })] },
    });
    await screen.findByTestId('chat-attachments');
    sendText('please inspect');

    socket.emit({
      type: 'error',
      detail: 'Attachments are not supported by this chat yet.',
    });
    expect(
      screen.getByText(/Attachments are not supported/i),
    ).toBeInTheDocument();
  });
});

describe('ChatPanel — tool frame call_id, late frames, and unknown frames (#17307)', () => {
  it('matches tool_result by call_id, clears running indicator, and handles unknown call_id', async () => {
    render(<ChatPanel />);
    const socket = await openSocket();
    sendText('run two');

    socket.emit(
      { type: 'tool_call_started', call_id: 'c1', tool: 'run_sim' },
      { type: 'tool_call_started', call_id: 'c2', tool: 'run_sim' },
    );
    expect(screen.getAllByTestId('chat-tool-running')).toHaveLength(2);

    // Resolve c2 first using the spec alias `tool_result`
    socket.emit({
      type: 'tool_result',
      call_id: 'c2',
      tool: 'run_sim',
      detail: 'second done',
    });
    expect(screen.getAllByTestId('chat-tool-running')).toHaveLength(1);

    socket.emit(
      { type: 'tool_error', call_id: 'c1', tool: 'run_sim', detail: 'first failed' },
      { type: 'complete', session_id: 's-1' },
      // Late tool result for an unknown call_id after complete must render visibly with no stuck spinner
      { type: 'tool_result', call_id: 'c-unknown', tool: 'post_hook', detail: 'late ok' },
    );
    expect(screen.queryByTestId('chat-tool-running')).not.toBeInTheDocument();
    expect(screen.queryByTestId('chat-streaming')).not.toBeInTheDocument();
    const bubbles = screen.getAllByTestId('chat-bubble-tool');
    expect(bubbles).toHaveLength(3);
    expect(bubbles[0]).toHaveTextContent(/run_sim.*failed/);
    expect(bubbles[0]).toHaveTextContent('first failed');
    expect(bubbles[1]).toHaveTextContent(/run_sim.*done/);
    expect(bubbles[1]).toHaveTextContent('second done');
    expect(bubbles[2]).toHaveTextContent(/post_hook.*done/);
    expect(bubbles[2]).toHaveTextContent('late ok');
  });

  it('ignores unknown frame types safely and continues rendering chunks', async () => {
    render(<ChatPanel />);
    const socket = await openSocket();
    socket.emit(
      { type: 'unknown_future_frame', payload: { nested: true } },
      { type: 'chunk', content: 'still alive' },
      { type: 'complete', session_id: 's-1' },
    );
    expect(screen.getByText('still alive')).toBeInTheDocument();
    expect(screen.getByTestId('chat-status').textContent).toMatch(/Connected/);
  });
});

describe('ChatPanel — session resume, fallback, reconnect, and host context (#17307)', () => {
  it('resumes a stored session id, requests history, and restores transcript without opening /new', async () => {
    window.localStorage.setItem('upstreamdrift.chat.sessionId', 'sess-stored-42');
    render(<ChatPanel />);
    const socket = await openSocket();

    expect(socket.url).toMatch(/\/ws\/chat\/sess-stored-42$/);
    socket.emit({
      type: 'session_info',
      session_id: 'sess-stored-42',
      resumed: true,
    });

    expect(socket.sent).toContainEqual({ action: 'history' });
    expect(screen.getByTestId('chat-session-status')).toHaveTextContent(/resumed/i);

    socket.emit({
      type: 'history',
      messages: [
        { role: 'user', content: 'prior question' },
        { role: 'assistant', content: 'prior answer' },
      ],
    });
    expect(screen.getByText('prior question')).toBeInTheDocument();
    expect(screen.getByText('prior answer')).toBeInTheDocument();
  });

  it('preserves typed draft and notifies user when stored session expires on server', async () => {
    window.localStorage.setItem('upstreamdrift.chat.sessionId', 'sess-expired-1');
    render(<ChatPanel />);
    const socket = await openSocket();

    expect(socket.url).toMatch(/\/ws\/chat\/sess-expired-1$/);

    // User has typed a draft before session_info confirms fallback.
    const textarea = screen.getByTestId('chat-input') as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: 'unsent important draft' } });

    socket.emit({
      type: 'session_info',
      session_id: 'sess-fresh-99',
      resumed: false,
    });

    // Draft MUST stay intact; new session id persisted; restart notice visible.
    expect(textarea.value).toBe('unsent important draft');
    expect(window.localStorage.getItem('upstreamdrift.chat.sessionId')).toBe(
      'sess-fresh-99',
    );
    expect(screen.getByText(/session.*new session/i)).toBeInTheDocument();
    // Should NOT request history for a brand-new fallback session.
    expect(socket.sent).not.toContainEqual({ action: 'history' });
  });

  it('reconnects to the active session after mid-stream drop without duplicating chunks', async () => {
    vi.useFakeTimers();
    try {
      render(<ChatPanel />);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10);
      });
      const first = FakeSocket.instances[0];
      expect(first.readyState).toBe(FakeSocket.OPEN);

      first.emit({ type: 'session_info', session_id: 'sess-live-7', resumed: false });
      sendText('stream me');
      first.emit({ type: 'chunk', content: 'Hello ' });
      expect(screen.getByText('Hello')).toBeInTheDocument();

      // Drop socket mid-stream and let exponential backoff reconnect fire.
      act(() => {
        first.close();
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600);
      });

      expect(FakeSocket.instances.length).toBeGreaterThanOrEqual(2);
      const second = FakeSocket.instances[1];
      expect(second.url).toMatch(/\/ws\/chat\/sess-live-7$/);

      second.emit(
        { type: 'session_info', session_id: 'sess-live-7', resumed: true },
        { type: 'chunk', content: 'world!' },
        { type: 'complete', session_id: 'sess-live-7' },
      );

      expect(screen.getByText('Hello world!')).toBeInTheDocument();
      expect(screen.getAllByTestId('chat-bubble-assistant')).toHaveLength(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it('forwards typed host_context without fabricating absent optional fields', async () => {
    render(
      <ChatPanel
        hostContext={{
          active_tile_id: 'sim_run',
          selected_run_id: 'run-12',
        }}
      />,
    );
    const socket = await openSocket();
    sendText('analyze run');

    expect(socket.sent[0]).toEqual({
      action: 'send',
      message: 'analyze run',
      host_context: {
        active_tile_id: 'sim_run',
        selected_run_id: 'run-12',
      },
    });
    expect(
      Object.prototype.hasOwnProperty.call(
        socket.sent[0].host_context as Record<string, unknown>,
        'current_pose_ref',
      ),
    ).toBe(false);
  });

  it('recomputes resume verdict on forged session_info and enforces DbC validators', () => {
    // Forged record: server claims resumed=true even though session_id differs.
    expect(
      resolveSessionInfo('sess-expected', {
        session_id: 'sess-different',
        resumed: true,
      }),
    ).toEqual({ sessionId: 'sess-different', outcome: 'restarted' });

    // DbC: reject bool, number, NaN, Infinity, array, sentinel 'new', and traversal.
    for (const bad of [true, 42, Number.NaN, Number.POSITIVE_INFINITY, 'new', '../x', '']) {
      expect(isValidSessionId(bad)).toBe(false);
    }
    for (const badField of [true, 123, Number.NaN, Number.POSITIVE_INFINITY, {}]) {
      expect(() =>
        sanitizeHostContext({ active_tile_id: badField as unknown as string }),
      ).toThrow(TypeError);
    }
    expect(() =>
      sanitizeHostContext({ active_tile_id: 'a'.repeat(257) }),
    ).toThrow(RangeError);
    expect(sanitizeHostContext({ active_tile_id: '   ' })).toBeUndefined();
  });
});
