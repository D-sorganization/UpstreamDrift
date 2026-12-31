import { useEffect, useRef, useState } from 'react';
import { parseClip, type Clip } from './traceSamples';

const field = 'flex min-w-0 flex-1 flex-col gap-1';

export function ClipPicker({
  label,
  onLoad,
}: {
  label: string;
  onLoad: (clip: Clip | null) => void;
}) {
  const [error, setError] = useState('');
  const ticket = useRef(0);
  useEffect(
    () => () => {
      ticket.current += 1;
    },
    [],
  );
  async function read(file: File) {
    const id = ++ticket.current;
    setError('');
    onLoad(null);
    try {
      if (file.size > 16 * 1024 * 1024) throw new RangeError('Choose a file under 16 MiB');
      const clip = parseClip(JSON.parse(await file.text()));
      if (id === ticket.current) onLoad(clip);
    } catch (cause) {
      if (id !== ticket.current) return;
      setError(
        cause instanceof Error && !(cause instanceof SyntaxError)
          ? cause.message
          : 'Cannot read the selected JSON',
      );
    }
  }
  return (
    <div className={field}>
      <label className={field}>
        {label}
        <input
          type="file"
          accept=".json,application/json"
          className="w-full text-xs file:mr-2 file:min-h-11 file:rounded file:border file:px-2"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void read(file);
          }}
        />
      </label>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
