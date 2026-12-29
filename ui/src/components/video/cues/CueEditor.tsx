import { Button } from '@/components/ui/Button';
import { Input } from '@/components/ui/Input';
import { interval, type Cue } from './lesson';

interface Props {
  cue: Cue;
  set: (next: Cue) => void;
  mark: (part: 'start' | 'end' | 'still') => void;
  seek: (time: number) => void;
  loop: () => void;
}
export function CueEditor({ cue, set, mark, seek, loop }: Props) {
  return (
    <div className="space-y-3 rounded-lg border border-token-border p-3 text-xs">
      <label className="block">
        Cue title
        <Input
          className="mt-1 block w-full"
          value={cue.title}
          maxLength={80}
          onChange={(e) => set({ ...cue, title: e.target.value })}
        />
      </label>
      <div className="font-semibold tabular-nums">{interval(cue)}</div>
      <div className="flex flex-wrap gap-1">
        <Button size="sm" variant="secondary" onClick={() => mark('start')}>
          Start here
        </Button>
        <Button size="sm" variant="secondary" onClick={() => mark('end')}>
          End here
        </Button>
        <Button size="sm" variant="secondary" onClick={() => mark('still')}>
          Still here
        </Button>
      </div>
      <div className="flex flex-wrap gap-1">
        <Button size="sm" variant="secondary" onClick={() => seek(cue.start)}>
          Go to start
        </Button>
        <Button
          size="sm"
          aria-label="Loop cue"
          disabled={cue.end === null}
          disabledReason="Set an end after the start"
          onClick={loop}
        >
          Loop cue
        </Button>
      </div>
      {(['observation', 'practice'] as const).map((k) => (
        <label key={k} className="block">
          {k === 'practice' ? 'Practice cue' : 'Observation'}
          <textarea
            rows={2}
            maxLength={800}
            className="mt-1 block w-full rounded border border-token-border bg-surface p-2 text-sm"
            value={cue[k]}
            onChange={(e) => set({ ...cue, [k]: e.target.value })}
          />
        </label>
      ))}
    </div>
  );
}
