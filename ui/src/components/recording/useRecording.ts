import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/fetch';
import type { PlaybackState, RecordingInfo } from '@/pages/MotionCapture';
import { FramePages } from './pages';
import { RecordedPlayer, idle, type PlaybackView, type Command } from './player';

function connect(recording: RecordingInfo, render: (view: PlaybackView) => void) {
  const { total_frames: size, name, frame_rate: rate } = recording;
  const base = '/api/tools/motion-capture';
  const pages = new FramePages(size, (start, count, signal) =>
    apiFetch(base + '/frames/' + encodeURIComponent(name) + '?start=' + start + '&count=' + count, {
      signal,
    }),
  );
  async function notify(action: Command, index: number, signal: AbortSignal) {
    const state = await apiFetch<PlaybackState>(base + '/playback', {
      method: 'POST',
      signal,
      body: JSON.stringify({
        recording_name: name,
        action,
        seek_frame: action === 'seek' ? index : null,
      }),
    });
    if (state.recording_name !== name || state.total_frames !== size)
      throw new Error('The recording changed. Select it again.');
  }
  return new RecordedPlayer(pages, size, rate, notify, render);
}

export function useRecording() {
  const [recording, select] = useState<RecordingInfo | null>(null);
  const [snapshot, present] = useState<{ owner: RecordingInfo; data: PlaybackView } | null>(null);
  const view = snapshot && snapshot.owner === recording ? snapshot.data : idle;
  const player = useRef<RecordedPlayer | null>(null);
  useEffect(() => {
    if (!recording) return;
    const session = connect(recording, (data) => present({ owner: recording, data }));
    player.current = session;
    void session.open();
    return () => {
      session.dispose();
      player.current = null;
    };
  }, [recording]);
  useEffect(() => {
    if (view.status !== 'playing') return;
    if (document.hidden) {
      void player.current?.command('pause');
      return;
    }
    let request = requestAnimationFrame(function update() {
      player.current?.tick();
      request = requestAnimationFrame(update);
    });
    const onVisibility = () => {
      if (document.hidden) void player.current?.command('pause');
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      cancelAnimationFrame(request);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [view.status]);
  const choose = useCallback((item: RecordingInfo | null) => {
    select(item ? { ...item } : null);
    present(null);
  }, []);
  return {
    recording,
    view,
    choose,
    command: (action: Command, index?: number) => {
      void player.current?.command(action, index);
    },
    rate: (speed: number) => player.current?.rate(speed),
  };
}
