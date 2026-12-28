import { useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import driver from './driver.json';
import iron from './iron.json';
import { CoordinationViewer } from './CoordinationViewer';
import { readReplay, type Replay } from './trajectory';

type Selection = { id: number; name: string; data?: Replay; reference?: boolean; error?: string };

function useTrial() {
  const [trial, setTrial] = useState<Selection>({ id: 0, name: '' });
  const revision = useRef(0);
  function clear() {
    setTrial({ id: ++revision.current, name: '' });
  }
  async function open(file: File) {
    const id = ++revision.current;
    const name = file.name;
    setTrial({ id, name });
    try {
      if (file.size > 2 * 1024 * 1024) throw new Error('Choose a file up to 2 MiB.');
      const data = readReplay(JSON.parse(await file.text()));
      if (id === revision.current) setTrial({ id, name, data });
    } catch (reason) {
      const error =
        reason instanceof Error && !(reason instanceof SyntaxError)
          ? reason.message
          : 'Cannot read this JSON file.';
      if (id === revision.current) setTrial({ id, name, error });
    }
  }
  function choose(key: 'driver' | 'iron') {
    const data = readReplay(key === 'driver' ? driver : iron);
    setTrial({
      id: ++revision.current,
      name: key === 'driver' ? 'Tour Average · Driver' : 'Tour Average · 7-iron',
      data,
      reference: true,
    });
  }
  return { trial, clear, open, choose };
}

function TrialInput({ side, selection }: { side: 'A' | 'B'; selection: ReturnType<typeof useTrial> }) {
  const { trial, clear, open } = selection;
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2 rounded-lg border border-token-border p-2 text-sm">
      <span className="min-w-0 flex-1 basis-24 wrap-anywhere">
        {trial.name || (side === 'A' ? 'First recording' : 'Optional comparison')}
      </span>
      <label className="relative inline-flex min-h-10 cursor-pointer items-center rounded bg-(--sidekick-color-selection) px-3 font-semibold text-(--sidekick-color-selection-text) focus-within:outline-2">
        {trial.name ? 'Replace' : 'Choose'} {side}
        <input
          type="file"
          aria-label={'Trial ' + side + ' JSON'}
          accept=".json,application/json"
          className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = '';
            if (file) void open(file);
          }}
        />
      </label>
      {trial.name && (
        <Button variant="secondary" onClick={clear}>
          Remove {side}
        </Button>
      )}
      {trial.error && <p role="alert">{trial.error}</p>}
    </div>
  );
}

export function CoordinationLab() {
  const a = useTrial(),
    b = useTrial();
  return (
    <div className="space-y-4">
      <p className="text-sm text-token-muted">
        Load local downswing-turns/1 files from the turn_replay exporter. Files stay on this device.
        Start with A, then add B to compare recordings.
      </p>
      <div className="grid gap-3 sm:grid-cols-2">
        <TrialInput side="A" selection={a} />
        <TrialInput side="B" selection={b} />
      </div>
      {!a.trial.name && (
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="secondary" onClick={() => a.choose('driver')}>
            Use driver as A
          </Button>
          <Button variant="secondary" onClick={() => a.choose('iron')}>
            Use iron as A
          </Button>
        </div>
      )}
      {(!a.trial.name || a.trial.reference) && (
        <p className="text-sm text-token-muted">
          Each Tour Average example is a single capture. Use it to explore movement, without treating it
          as a target range.
        </p>
      )}
      {a.trial.data && (
        <CoordinationViewer
          key={a.trial.id + '-' + b.trial.id + '-' + !!b.trial.data}
          a={a.trial.data}
          b={b.trial.data}
        />
      )}
    </div>
  );
}
