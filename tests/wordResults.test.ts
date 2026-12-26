import { describe, expect, it } from 'vitest';
import {
  isLowConfidence,
  rankWordCandidates,
} from '../src/recognition/wordResults';
import { WORD_CONFIDENCE_THRESHOLD } from '../src/recognition/wordSettings';

const WORDS = [
  'hello',
  'thankyou',
  'please',
  'wake',
  'no',
  'listen',
  'look',
  'mouth',
  'pen',
];

function probabilitiesWith(top: Array<[index: number, value: number]>) {
  const probs = new Array<number>(WORDS.length).fill(0);
  for (const [index, value] of top) probs[index] = value;
  return probs;
}

describe('rankWordCandidates', () => {
  it('returns the top three words from the runtime word list', () => {
    const probs = probabilitiesWith([
      [0, 0.1],
      [4, 0.6],
      [7, 0.2],
      [8, 0.1],
    ]);
    expect(rankWordCandidates(probs, WORDS)).toEqual([
      { word: 'no', confidence: 0.6 },
      { word: 'mouth', confidence: 0.2 },
      { word: 'hello', confidence: 0.1 },
    ]);
  });

  it('keeps the earlier runtime word on ties and respects count bounds', () => {
    const probs = probabilitiesWith([
      [2, 0.25],
      [3, 0.25],
      [5, 0.25],
      [6, 0.25],
    ]);
    expect(rankWordCandidates(probs, WORDS, 3).map((c) => c.word)).toEqual([
      'please',
      'wake',
      'listen',
    ]);
    expect(rankWordCandidates(probs, WORDS, 0)).toEqual([]);
    expect(rankWordCandidates(probs, WORDS, 999)).toHaveLength(WORDS.length);
  });

  it('rejects malformed probability vectors', () => {
    expect(() => rankWordCandidates([0.5], WORDS)).toThrow(
      /word probabilities must have 9 values/,
    );
    const bad = probabilitiesWith([]);
    bad[3] = Number.NaN;
    expect(() => rankWordCandidates(bad, WORDS)).toThrow(
      /word probabilities\[3\] must be finite/,
    );
  });
});

describe('isLowConfidence', () => {
  it('underlines words strictly below the 0.6 threshold by default', () => {
    expect(WORD_CONFIDENCE_THRESHOLD).toBe(0.6);
    expect(isLowConfidence(0.599)).toBe(true);
    expect(isLowConfidence(0.6)).toBe(false);
    expect(isLowConfidence(0.9)).toBe(false);
    expect(isLowConfidence(0.6, 0.75)).toBe(true);
  });
});
