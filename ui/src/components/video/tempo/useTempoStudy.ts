import { useCallback, useState } from 'react';
import type { Library } from './tempo';

export type Phase = 'address' | 'top' | 'contact';
export type Times = Partial<Record<Phase, number>>;

interface Study {
  times: Times;
  fps: string;
  club: string;
  timing: string;
  library: Library | null;
  owner: string;
  clip: string;
}
type Patch = Partial<Study> | ((previous: Study) => Partial<Study>);

const blank: Study = {
  times: {},
  fps: '',
  club: '',
  timing: '',
  library: null,
  owner: 'Current player',
  clip: 'Video 1',
};

/** Keep one clip's marks outside the controls drawer, which unmounts when it closes. */
export function useTempoStudy(source: string | null) {
  const [saved, save] = useState({ source, study: blank });
  const change = useCallback(
    (patch: Patch) =>
      save((previous) => {
        const study = previous.source === source ? previous.study : blank;
        return { source, study: { ...study, ...(typeof patch === 'function' ? patch(study) : patch) } };
      }),
    [source],
  );
  return { ...(saved.source === source ? saved.study : blank), change };
}

export type TempoStudy = ReturnType<typeof useTempoStudy>;
