import { useMemo, useRef, useState } from 'react';
import { parseTrc, MAX_FILE_BYTES, type Clip } from './trc';
import { register, type Up } from './stance';

function firstAvailable(clip: Clip) {
  const ankles = ['LAnkleOut', 'RAnkleOut'].map((name) => clip.names.indexOf(name));
  return Math.max(
    0,
    clip.frames.findIndex((frame) => ankles.every((i) => frame.points[i])),
  );
}

interface Selection {
  clip: Clip;
  stance: number;
  anchor: number;
  up: Up;
}

function toView(selection: Omit<Selection, 'anchor'> | null) {
  if (!selection) return null;
  try {
    return { data: register(selection.clip, selection.up, selection.stance), error: null };
  } catch (reason) {
    return {
      data: null,
      error: reason instanceof Error ? reason.message : 'Cannot align this recording.',
    };
  }
}

export function useOpticalSource(label: string) {
  const revision = useRef(0);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [version, setVersion] = useState(0);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const { clip, stance, up, anchor } = selection ?? {};
  const view = useMemo(
    () => (clip && stance !== undefined && up ? toView({ clip, stance, up }) : null),
    [clip, stance, up],
  );
  async function read(file: File) {
    const id = ++revision.current;
    setSelection(null);
    setLoading(true);
    setError('');
    try {
      if (file.size > MAX_FILE_BYTES) throw new Error('TRC size exceeds 16 MiB.');
      const text = await file.text();
      if (id !== revision.current) return;
      const clip = parseTrc(text);
      setVersion(id);
      setSelection({ clip, stance: firstAvailable(clip), anchor: 0, up: 'y' });
    } catch (reason) {
      if (id === revision.current)
        setError(reason instanceof Error ? reason.message : 'Cannot read this file.');
    } finally {
      if (id === revision.current) setLoading(false);
    }
  }
  const update = (change: Partial<Selection>) => {
    if (selection) setSelection({ ...selection, ...change });
  };
  return {
    label,
    selection,
    loading,
    clip,
    up,
    view,
    read,
    update,
    error,
    version,
    registered: view?.data,
    index: anchor ?? 0,
    key: [version, up, stance, anchor].join('/'),
  };
}
