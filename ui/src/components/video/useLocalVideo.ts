import { useCallback, useEffect, useState } from 'react';

/** The component owns its media URL until replacement or unmount. */
export function useLocalVideo() {
  const [url, setUrl] = useState<string | null>(null);
  const choose = useCallback((file: File) => setUrl(URL.createObjectURL(file)), []);
  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL?.(url);
    },
    [url],
  );
  return [url, choose] as const;
}
