import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import type { BlobDownload } from '@/utils/saveBlob';
import { decode, encode, identify, handout, maxImportBytes, type Cue } from './lesson';

interface Props {
  file: Blob;
  duration: number;
  cues: Cue[];
  replace: (list: Cue[]) => void;
  download: BlobDownload;
}

function useIdentity(file: Blob) {
  const [result, set] = useState<{ file: Blob; id: string } | null>(null);
  useEffect(() => {
    const task = new AbortController();
    function finish(id: string) {
      if (!task.signal.aborted) set({ file, id });
    }
    void identify(file, globalThis.crypto?.subtle, task.signal).then(finish, () => finish(''));
    return () => task.abort();
  }, [file]);
  return result?.file === file ? result.id : null;
}

export function LessonFiles({ file, duration, cues, replace, download }: Props) {
  const id = useIdentity(file);
  const [error, report] = useState('');
  const [candidate, preview] = useState<Cue[] | null>(null);
  const ticket = useRef(0);
  useEffect(
    () => () => {
      ticket.current++;
    },
    [],
  );
  const ready = Boolean(id) && duration > 0;
  const identity = { id: id ?? '', size: file.size, duration };
  async function read(f: File) {
    const turn = ++ticket.current;
    preview(null);
    report('');
    try {
      if (f.size > maxImportBytes) throw new Error('Choose a lesson file up to 512 KiB.');
      const next = decode(await f.text(), identity);
      if (turn === ticket.current) preview(next);
    } catch (e) {
      if (turn === ticket.current)
        report(
          e instanceof SyntaxError
            ? 'Choose a valid lesson JSON file.'
            : e instanceof Error
              ? e.message
              : 'Cannot load this lesson.',
        );
    }
  }
  function save() {
    try {
      const json = encode(cues, identity);
      download(new Blob([json], { type: 'application/json' }), 'swing-lesson.json');
      report('');
    } catch (e) {
      report(e instanceof Error ? e.message : 'Cannot save this lesson.');
    }
  }
  return (
    <div className="space-y-2 text-xs">
      <div className="flex flex-wrap gap-2">
        <Button
          size="sm"
          disabled={!cues.length || !ready}
          disabledReason={!cues.length ? 'Add a cue first' : 'Video matching unavailable'}
          onClick={save}
        >
          Save lesson
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={!cues.length}
          disabledReason="Add a cue first"
          onClick={() =>
            download(
              new Blob([handout(cues)], { type: 'text/plain;charset=utf-8' }),
              'swing-lesson.txt',
            )
          }
        >
          Save handout
        </Button>
      </div>
      <label className="block">
        Load lesson
        <input
          className="mt-1 block w-full file:mr-2 file:cursor-pointer file:rounded file:bg-surface file:p-2 file:text-token-text"
          type="file"
          disabled={!ready}
          accept=".json,application/json"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = '';
            if (f) void read(f);
          }}
        />
      </label>
      {id === null && <p role="status">Checking this video on your device…</p>}
      {id === '' && <p>Cannot match this video here. You can still save a text handout.</p>}
      {error && <p role="alert">{error}</p>}
      {candidate && (
        <div className="space-y-2">
          <p>
            Found {candidate.length} cues for this clip. Replacing the lesson removes the current
            cues.
          </p>
          <div className="flex flex-wrap gap-2">
            <Button
              size="sm"
              onClick={() => {
                replace(candidate);
                preview(null);
              }}
            >
              Replace lesson
            </Button>
            <Button size="sm" variant="secondary" onClick={() => preview(null)}>
              Cancel import
            </Button>
          </div>
        </div>
      )}
      <p className="text-token-muted">
        Cues stay in memory until you change clips or leave this page. Save a copy to reopen with
        the same video. Downloads include notes and times. The lesson file also includes a video
        fingerprint.
      </p>
    </div>
  );
}
