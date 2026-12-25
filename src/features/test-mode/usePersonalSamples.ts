import { useCallback, useMemo, useRef, useState } from 'react';
import {
  replaceLetterSamples,
  taughtLetters as listTaughtLetters,
  type PersonalSample,
} from '../../recognition/personal';
import {
  clearPersonalSamples,
  loadPersonalSamples,
  savePersonalSamples,
} from './personalStorage';

export type UsePersonalSamplesResult = {
  samples: PersonalSample[];
  /** Always points at the latest samples, for per-frame recognition code. */
  samplesRef: { current: PersonalSample[] };
  taught: string[];
  storageError: string | null;
  saveLetter: (letter: string, batch: readonly PersonalSample[]) => boolean;
  forgetAll: () => boolean;
};

/**
 * Load personal samples from localStorage once and update them synchronously
 * in memory while attempting to persist. No sample data is logged or uploaded.
 */
export function usePersonalSamples(): UsePersonalSamplesResult {
  const [samples, setSamples] = useState<PersonalSample[]>(() => loadPersonalSamples());
  const samplesRef = useRef<PersonalSample[]>(samples);
  const [storageError, setStorageError] = useState<string | null>(null);

  const saveLetter = useCallback(
    (letter: string, batch: readonly PersonalSample[]): boolean => {
      const next = replaceLetterSamples(samplesRef.current, letter, batch);
      const persisted = savePersonalSamples(next);
      samplesRef.current = next;
      setSamples(next);
      setStorageError(
        persisted
          ? null
          : 'Could not store personal samples in this browser. They last only until this page closes.',
      );
      return persisted;
    },
    [],
  );

  const forgetAll = useCallback((): boolean => {
    const cleared = clearPersonalSamples();
    samplesRef.current = [];
    setSamples([]);
    setStorageError(
      cleared
        ? null
        : 'Could not clear stored samples from this browser. They were removed from this page only.',
    );
    return cleared;
  }, []);

  const taught = useMemo(() => listTaughtLetters(samples), [samples]);

  return { samples, samplesRef, taught, storageError, saveLetter, forgetAll };
}
