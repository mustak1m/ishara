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
  readFileSync(resolve(ROOT, 'public/models/words/v2/words_config.json'), 'utf8'),
);

describe('parseWordConfig', () => {
  it('reads the 245 supplied words and scores from words_config.json at runtime', () => {
    const config = parseWordConfig(rawConfig);
    const raw = rawConfig as {
      words: string[];
      seq: number;
      aspect: number;
      pose_points: number[];
      features: number;
      test_top1: number;
      test_top3: number;
      test_recordings: number;
      test_signers: number;
    };

    expect(config.words).toEqual(raw.words);
    expect(config.words).toHaveLength(245);
    expect(new Set(config.words).size).toBe(config.words.length);
    expect(config.words[0]).toBe('TV');
    expect(config.words[config.words.length - 1]).toBe('zipper');
    expect(config.seq).toBe(raw.seq);
    expect(config.aspect).toBe(raw.aspect);
    expect(config.posePoints).toEqual(raw.pose_points);
    expect(config.featureCount).toBe(raw.features);
    expect(config.scores).toEqual({
      testTop1: raw.test_top1,
      testTop3: raw.test_top3,
      testRecordings: raw.test_recordings,
      testSigners: raw.test_signers,
    });
  });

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
