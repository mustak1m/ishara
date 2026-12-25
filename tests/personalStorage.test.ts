import { describe, expect, it, vi } from 'vitest';
import {
  clearPersonalSamples,
  loadPersonalSamples,
  PERSONAL_SAMPLES_KEY,
  savePersonalSamples,
  type StorageLike,
} from '../src/features/test-mode/personalStorage';
import { FEATURE_COUNT } from '../src/recognition/types';

function fakeStorage(initial: Record<string, string> = {}): StorageLike & {
  data: Map<string, string>;
} {
  const data = new Map<string, string>(Object.entries(initial));
  return {
    data,
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => {
      data.set(key, value);
    },
    removeItem: (key) => {
      data.delete(key);
    },
  };
}

function features(): number[] {
  return new Array<number>(FEATURE_COUNT).fill(0).map((_, index) => index / 100);
}

describe('personal sample storage', () => {
  it('uses the prototype localStorage key', () => {
    expect(PERSONAL_SAMPLES_KEY).toBe('ishara_samples');
  });

  it('saves, loads and clears samples in the given storage', () => {
    const storage = fakeStorage();
    const samples = [
      { letter: 'A', features: features() },
      { letter: 'C', features: features().map((value) => value + 1) },
    ];
    expect(savePersonalSamples(samples, storage)).toBe(true);
    expect(storage.data.has('ishara_samples')).toBe(true);

    const loaded = loadPersonalSamples(storage);
    expect(loaded).toEqual(samples);
    expect(loaded[0]?.features).not.toBe(samples[0]?.features);

    expect(clearPersonalSamples(storage)).toBe(true);
    expect(storage.data.has('ishara_samples')).toBe(false);
    expect(loadPersonalSamples(storage)).toEqual([]);
  });

  it('handles missing, corrupted or malformed stored data safely', () => {
    expect(loadPersonalSamples(fakeStorage())).toEqual([]);
    expect(loadPersonalSamples(fakeStorage({ ishara_samples: '{not json' }))).toEqual([]);
    expect(loadPersonalSamples(fakeStorage({ ishara_samples: '{"a":1}' }))).toEqual([]);
    expect(loadPersonalSamples(fakeStorage({ ishara_samples: 'null' }))).toEqual([]);

    const valid = { letter: 'A', features: features() };
    const stored = JSON.stringify([
      valid,
      { letter: 'J', features: features() },
      { letter: 'B', features: [1, 2] },
      { letter: 'C', features: features().map((value, index) => (index === 3 ? null : value)) },
    ]);
    expect(loadPersonalSamples(fakeStorage({ ishara_samples: stored }))).toEqual([valid]);
  });

  it('returns safe failures when storage is missing or throws', () => {
    expect(loadPersonalSamples(null)).toEqual([]);
    expect(savePersonalSamples([], null)).toBe(false);
    expect(clearPersonalSamples(null)).toBe(false);

    const throwing: StorageLike = {
      getItem: () => {
        throw new Error('denied');
      },
      setItem: () => {
        throw new Error('quota');
      },
      removeItem: () => {
        throw new Error('denied');
      },
    };
    expect(loadPersonalSamples(throwing)).toEqual([]);
    expect(savePersonalSamples([], throwing)).toBe(false);
    expect(clearPersonalSamples(throwing)).toBe(false);
  });

  it('does not log personal sample data', () => {
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const error = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      const storage = fakeStorage();
      savePersonalSamples([{ letter: 'A', features: features() }], storage);
      loadPersonalSamples(storage);
      clearPersonalSamples(storage);
      expect(log).not.toHaveBeenCalled();
      expect(warn).not.toHaveBeenCalled();
      expect(error).not.toHaveBeenCalled();
    } finally {
      log.mockRestore();
      warn.mockRestore();
      error.mockRestore();
    }
  });
});
