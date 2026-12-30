import { Button } from '@/components/ui/Button';

interface Props {
  label: string;
  error: string | null;
  retry: () => void;
}

/** The current request has not produced a card or plot yet. */
export function RunReadingStatus({ label, error, retry }: Props) {
  if (error === null) {
    return (
      <p role="status" className="text-xs text-token-muted">
        Loading {label.toLowerCase()}…
      </p>
    );
  }
  return (
    <div className="space-y-2 text-xs">
      <p className="text-red-400 wrap-anywhere" role="alert">
        {label} unavailable: {error}
      </p>
      <Button variant="secondary" size="sm" className="min-h-11" onClick={retry}>
        Retry {label.toLowerCase()}
      </Button>
    </div>
  );
}
