import { useState } from 'react';
import type { Lesson } from './LessonStudio';
/** Only the exact file that owns the saved notes can display them. */
export function useLesson(file: Blob | null) {
  const [saved, store] = useState<{ file: Blob | null; lesson: Lesson } | null>(null);
  if (saved && saved.file !== file) store(null);
  return {
    lesson: saved && file === saved.file ? saved.lesson : { cues: [], index: 0 },
    update: (lesson: Lesson) => store({ file, lesson }),
  };
}
