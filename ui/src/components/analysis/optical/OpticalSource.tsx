import { useState } from 'react';
import { Select } from '@/components/ui/Select';
import type { Clip } from './trc';
import type { Up } from './stance';
import type { useOpticalSource } from './useOpticalSource';
/** An invalid anchor never silently selects a neighbour. Restore the previous ID on blur. */
function FrameNumber({
  label,
  clip,
  index,
  select,
}: {
  label: string;
  clip: Clip;
  index: number;
  select: (i: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const value = draft ?? String(clip.frames[index].id);
  const invalid = Number(value) !== clip.frames[index].id || !value;
  return (
    <input
      type="number"
      aria-label={label}
      min={clip.frames[0].id}
      max={clip.frames[clip.frames.length - 1].id}
      className="w-[5.5rem] max-w-full rounded border border-token-border bg-canvas px-2 py-1 tabular-nums"
      value={value}
      aria-invalid={invalid}
      onBlur={() => setDraft(null)}
      onChange={(e) => {
        const next = e.target.value;
        setDraft(next);
        const i = clip.frames.findIndex((f) => f.id === Number(next));
        if (next && i >= 0) select(i);
      }}
    />
  );
}

export function OpticalSource({ source }: { source: ReturnType<typeof useOpticalSource> }) {
  const { label, selection, loading, clip, up, view, read, update, error, version } = source;
  return (
    <div className="min-w-0 space-y-2 rounded-lg border border-token-border bg-surface p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-1">
        <b className="text-sm">
          {label === 'Reference' ? 'A' : 'B'} · {label}
        </b>
        {clip && (
          <span className="text-token-muted">
            {clip.rate} Hz · {clip.frames.length} frames
            {view?.data ? ' · ' + Math.round(view.data.width * 1000) + ' mm stance' : ''}
          </span>
        )}
      </div>
      <input
        type="file"
        accept=".trc"
        aria-label={label + ' TRC'}
        className="block w-full min-w-0 truncate"
        onClick={(e) => {
          // Browsers skip change when a corrected file is selected at the same path.
          if (error) e.currentTarget.value = '';
        }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void read(file);
        }}
      />
      {loading && <p role="status">Reading markers…</p>}
      {selection && (
        <div key={version} className="flex flex-wrap items-end gap-2">
          <label>
            Up axis
            <Select
              className="mt-1 block"
              inputSize="sm"
              value={up}
              onChange={(e) => update({ up: e.target.value as Up })}
              aria-label={label + ' up axis'}
            >
              <option value="y">Y</option>
              <option value="z">Z</option>
            </Select>
          </label>
          <label className="grid gap-1">
            Stance frame
            <FrameNumber
              label={label + ' stance frame'}
              clip={selection.clip}
              index={selection.stance}
              select={(stance) => update({ stance })}
            />
          </label>
          <label className="grid gap-1">
            Zero frame
            <FrameNumber
              label={label + ' zero frame'}
              clip={selection.clip}
              index={selection.anchor}
              select={(anchor) => update({ anchor })}
            />
          </label>
          <input
            className="w-full touch-target"
            type="range"
            aria-label={label + ' zero scrubber'}
            min={0}
            max={selection.clip.frames.length - 1}
            value={selection.anchor}
            aria-valuetext={'Frame ' + selection.clip.frames[selection.anchor].id}
            onChange={(e) => update({ anchor: Number(e.target.value) })}
          />
        </div>
      )}
      {(error || view?.error) && <p role="alert">{error || view?.error}</p>}
    </div>
  );
}
