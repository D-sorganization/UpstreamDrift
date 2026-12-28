import { useState } from 'react';
import { Button } from '@/components/ui/Button';
import { LessonStudio, type LessonProps } from './LessonStudio';

import type { useLesson } from './useLesson';
export function LessonControl(
  props: Omit<LessonProps, 'open' | 'close'> & { notebook: ReturnType<typeof useLesson> },
) {
  const [open, show] = useState(false);
  return (
    <>
      <Button
        size="sm"
        className="w-full"
        variant="secondary"
        aria-haspopup="dialog"
        onClick={() => show(true)}
      >
        Lesson cues
      </Button>
      <LessonStudio {...props} open={open} close={() => show(false)} />
    </>
  );
}
