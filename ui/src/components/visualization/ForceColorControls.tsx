import { useId, useState } from 'react';
import { BLEND_MODES, validateForceColorScale } from './forceColors';
import type { BlendMode, ForceColorScale } from './forceColors';

interface Props {
  scale: ForceColorScale;
  onChange: (scale: ForceColorScale) => void;
}

/** Reusable display settings; hosts persist validated values and own load data. */
export function ForceColorControls({ scale, onChange }: Props) {
  const id = useId();
  const [edits, setEdits] = useState<Partial<ForceColorScale>>({});
  const [error, setError] = useState('');
  const draft = { ...scale, ...edits };
  const apply = () => {
    try {
      onChange(validateForceColorScale({ ...draft, enabled: scale.enabled }));
      setEdits({});
      setError('');
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Invalid settings');
    }
  };
  return <fieldset className="w-full min-w-0 space-y-3 p-3 text-sm [overflow-wrap:anywhere] [&_input]:max-w-full [&_select]:max-w-full">
    <legend className="sr-only">Segment Force Colors</legend>
    <label className="flex items-center gap-2"><input className="touch-target shrink-0" type="checkbox" checked={scale.enabled}
      onChange={event => onChange({ ...scale, enabled: event.target.checked })} />
      Color Segments by Axial Force</label>
    {([
      ['tension_limit_n', 'Tension Saturation (N)'],
      ['compression_limit_n', 'Compression Saturation (N)'],
      ['deadband_n', 'Neutral Band ± (N)'],
    ] as const).map(([key, label]) => <div key={key}>
      <label htmlFor={`${id}-${key}`}>{label}</label>
      <input className="block w-full rounded border border-token-border bg-canvas px-2 py-1" id={`${id}-${key}`} type="number" min="0" step="any" value={draft[key]}
        onChange={event => setEdits({ ...edits, [key]: event.target.value === '' ? NaN : Number(event.target.value) })} />
    </div>)}
    {([
      ['tension_color', 'Tension Color'], ['compression_color', 'Compression Color'],
      ['neutral_color', 'Neutral Color'],
    ] as const).map(([key, label]) => <div key={key} className="flex items-center justify-between gap-2">
      <label htmlFor={`${id}-${key}`}>{label}</label>
      <input className="touch-target" id={`${id}-${key}`} type="color" value={draft[key]}
        onChange={event => setEdits({ ...edits, [key]: event.target.value })} />
    </div>)}
    <div>
      <label htmlFor={`${id}-opacity`}>Overlay Opacity</label>
      <input className="block w-full" id={`${id}-opacity`} type="range" min="0" max="1" step="0.05" value={draft.opacity}
        onChange={event => setEdits({ ...edits, opacity: Number(event.target.value) })} />
      <output htmlFor={`${id}-opacity`}>{Math.round(draft.opacity * 100)}%</output>
    </div>
    <div>
      <label htmlFor={`${id}-blend_mode`}>Blend Mode</label>
      <select className="block w-full rounded border border-token-border bg-canvas px-2" id={`${id}-blend_mode`} value={draft.blend_mode}
        onChange={event => setEdits({ ...edits, blend_mode: event.target.value as BlendMode })}>
        {BLEND_MODES.map(mode => <option key={mode} value={mode}>
          {mode === 'replace' ? 'Replace Segment Color' : 'Tint Segment Color'}</option>)}
      </select>
    </div>
    <button type="button" onClick={apply}>Apply Colors and Ranges</button>
    {error && <p role="alert">{error}</p>}
    <p>
      <span style={{ color: scale.compression_color }} aria-hidden>■</span> Compression ≤ −{scale.compression_limit_n} N ·{' '}
      <span style={{ color: scale.neutral_color }} aria-hidden>■</span> Neutral ±{scale.deadband_n} N ·{' '}
      <span style={{ color: scale.tension_color }} aria-hidden>■</span> Tension ≥ +{scale.tension_limit_n} N
    </p>
    <p>Positive = tension; negative = compression. Values clip at the limits.
      Unavailable samples keep their original color. Axial force is not stress.</p>
  </fieldset>;
}
