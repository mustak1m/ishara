import { parsePersonalSamples, type PersonalSample } from '../../recognition/personal';

/** Same key the prototype used; data never leaves the browser. */
export const PERSONAL_SAMPLES_KEY = 'ishara_samples';

export type StorageLike = {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
};

function browserStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage;
  } catch {
    return null;
  }
}

/** Load valid personal samples, ignoring missing or malformed data. */
export function loadPersonalSamples(
  storage: StorageLike | null = browserStorage(),
): PersonalSample[] {
  if (storage === null) return [];
  try {
    const stored = storage.getItem(PERSONAL_SAMPLES_KEY);
    if (stored === null) return [];
    return parsePersonalSamples(JSON.parse(stored) as unknown);
  } catch {
    return [];
  }
}

/** Persist samples locally. Returns false if storage is unavailable/full. */
export function savePersonalSamples(
  samples: readonly PersonalSample[],
  storage: StorageLike | null = browserStorage(),
): boolean {
  if (storage === null) return false;
  try {
    storage.setItem(PERSONAL_SAMPLES_KEY, JSON.stringify(samples));
    return true;
  } catch {
    return false;
  }
}

/** Remove all personal samples from local storage. */
export function clearPersonalSamples(
  storage: StorageLike | null = browserStorage(),
): boolean {
  if (storage === null) return false;
  try {
    storage.removeItem(PERSONAL_SAMPLES_KEY);
    return true;
  } catch {
    return false;
  }
}
