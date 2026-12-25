/**
 * Chat Page — hosts the ChatPanel component in a centered container.
 *
 * Wires the chat WebSocket UI from src/api/routes/chat_ws.py into a
 * routable page (#3505).
 */

import { useMemo } from 'react';
import { ChatPanel, type ChatHostContext } from '@/components/ui/ChatPanel';

function readHostContextFromLocation(): ChatHostContext | undefined {
  if (typeof window === 'undefined') return undefined;
  const params = new URLSearchParams(window.location.search);
  const ctx: ChatHostContext = {};
  const tile = params.get('tile')?.trim();
  const run = params.get('run')?.trim();
  const pose = params.get('pose')?.trim();
  if (tile) ctx.active_tile_id = tile;
  if (run) ctx.selected_run_id = run;
  if (pose) ctx.current_pose_ref = pose;
  return Object.keys(ctx).length > 0 ? ctx : undefined;
}

export function ChatPage() {
  const hostContext = useMemo(() => readHostContextFromLocation(), []);
  return (
    // #7419: single wrapper — ChatPanel owns its own `max-w-3xl`, so the
    // previous nested flex wrappers were redundant.
    <div className="sidekick-shell w-full h-screen flex justify-center p-2 sm:p-4">
      <ChatPanel hostContext={hostContext} />
    </div>
  );
}

export default ChatPage;
