import { useState } from 'react';
import { Button } from '@/components/ui/Button';
import { saveBlob } from '@/utils/saveBlob';
import { maxCueLength, sessionHandout } from './handout';
import type { Check } from './sensitivity';

type Props = { data: Check; selected: number };
type Snapshot = Props & { html: string };

function Editor({ data, selected }: Props) {
  const [cue, setCue] = useState('');
  const [all, setAll] = useState(false);
  const [snapshot, save] = useState<Snapshot | null>(null);
  const preview = snapshot?.data === data && snapshot.selected === selected ? snapshot.html : null;
  return (
    <div className="mt-2 space-y-2">
      <label className="block">
        Coach Cue
        <textarea
          className="block min-h-20 w-full rounded border border-current bg-transparent p-2"
          maxLength={maxCueLength}
          value={cue}
          onChange={(e) => {
            setCue(e.target.value);
            save(null);
          }}
        />
      </label>
      <label className="flex min-h-11 items-center gap-2">
        <input
          type="checkbox"
          checked={all}
          onChange={(e) => {
            setAll(e.target.checked);
            save(null);
          }}
        />
        Include All Swings
      </label>
      <p className="text-xs">
        Check your cue, measurement and event labels for names. The saved page includes session
        statistics, the reference and {all ? 'all swing rows' : 'swing ' + (selected + 1)}. It omits
        filenames and capture identifiers.
      </p>
      <Button
        variant="secondary"
        onClick={() =>
          save({
            data,
            selected,
            html: sessionHandout({ data, selected, all, cue }),
          })
        }
      >
        Preview Handout
      </Button>
      {preview && (
        <>
          <iframe
            title="Session Handout Preview"
            sandbox=""
            srcDoc={preview}
            className="block h-96 w-full rounded border-0 bg-white"
          />
          <Button
            variant="secondary"
            onClick={() => {
              saveBlob(
                new Blob([preview], { type: 'text/html;charset=utf-8' }),
                'swing-session.html',
              );
            }}
          >
            Save Handout
          </Button>
          <p className="text-xs">Open the saved HTML file in a browser to print or save as PDF.</p>
        </>
      )}
    </div>
  );
}

export function HandoutBuilder(props: Props) {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <Button variant="secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        Prepare Session Handout
      </Button>
      {open && <Editor {...props} />}
    </div>
  );
}
