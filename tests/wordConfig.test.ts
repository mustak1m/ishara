import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  parseWordConfig,
  WordModelValidationError,
  wordLabel,
} from '../src/recognition/wordTypes';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const rawConfig: unknown = JSON.parse(
  readFileSync(resolve(ROOT, 'public/models/words/v3/words_config.json'), 'utf8'),
);

describe('parseWordConfig', () => {

  it('accepts any non-empty unique runtime word list without hardcoding the classes', () => {
    const config = parseWordConfig({
      words: ['alpha', 'beta'],
      seq: 32,
      aspect: 0.75,
      pose_points: [0, 11, 12, 13, 14, 15, 16],
      features: 198,
    });
    expect(config.words).toEqual(['alpha', 'beta']);
    expect(config.scores).toEqual({
      testTop1: null,
      testTop3: null,
      testRecordings: null,
      testSigners: null,
    });
  });

  it('rejects malformed config payloads with clear validation errors', () => {
    const valid = rawConfig as Record<string, unknown>;
    expect(() => parseWordConfig(null)).toThrow(WordModelValidationError);
    expect(() => parseWordConfig([])).toThrow(/must be an object/);
    expect(() => parseWordConfig({ ...valid, words: [] })).toThrow(
      /non-empty array/,
    );
    expect(() => parseWordConfig({ ...valid, words: ['a', 1] })).toThrow(
      /words\[1\] must be a non-empty string/,
    );
    expect(() => parseWordConfig({ ...valid, words: ['a', 'a'] })).toThrow(
      /duplicate/,
    );
    expect(() => parseWordConfig({ ...valid, seq: 16 })).toThrow(/seq must be 32/);
    expect(() => parseWordConfig({ ...valid, aspect: 0 })).toThrow(
      /aspect must be a positive finite number/,
    );
    expect(() =>
      parseWordConfig({ ...valid, pose_points: [0, 11, 12, 13, 14, 15] }),
    ).toThrow(/pose_points must be/);
    expect(() => parseWordConfig({ ...valid, features: 197 })).toThrow(
      /features must be 198/,
    );
    expect(() => parseWordConfig({ ...valid, test_top1: 'high' })).toThrow(
      /test_top1 must be a finite number/,
    );
    expect(() => parseWordConfig({ ...valid, test_signers: 1.5 })).toThrow(
      /test_signers must be a non-negative integer/,
    );
  });
});

describe('wordLabel', () => {
  it('shows the accepted aliases and keeps model keys unchanged', () => {
    expect(wordLabel('thankyou')).toBe('thank you');
    expect(wordLabel('wake')).toBe('wake / awake');
    expect(wordLabel('listen')).toBe('listen / hear');
    expect(wordLabel('look')).toBe('look / see');
    expect(wordLabel('mouth')).toBe('mouth / lips');
    expect(wordLabel('pen')).toBe('pen / pencil');
    expect(wordLabel('hello')).toBe('hello');
    expect(wordLabel('TV')).toBe('TV');
  });
});
