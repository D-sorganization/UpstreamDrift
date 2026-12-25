/**
 * ChatPanel protocol coverage for issue #17307: tool frames render and
 * an attachment never goes out without a message.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, fireEvent, waitFor, act, cleanup } from '@testing-library/react';
import { screen } from '@testing-library/dom';
import { ChatPanel } from './ChatPanel';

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
  vi.stubGlobal('WebSocket', FakeSocket);
});

afterEach(() => {
  cleanup();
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
});
