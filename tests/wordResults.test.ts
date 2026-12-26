import { describe, expect, it } from 'vitest';
import {
  appendWord,
  averageWordProbabilities,
  pushWordProbabilities,
  rankWordCandidates,
} from '../src/recognition/wordResults';
import { WORD_CLASSES, wordLabel } from '../src/recognition/wordTypes';

function probabilitiesWith(top: Array<[index: number, value: number]>) {
  const probs = new Array<number>(WORD_CLASSES.length).fill(0);
  for (const [index, value] of top) probs[index] = value;
  return probs;
}

describe('rankWordCandidates', () => {
  it('returns the top three words with frozen class labels', () => {
    const probs = probabilitiesWith([
      [0, 0.1],
      [4, 0.6],
      [7, 0.2],
      [19, 0.1],
    ]);
    expect(rankWordCandidates(probs)).toEqual([
      { word: 'no', confidence: 0.6 },
      { word: 'why', confidence: 0.2 },
      { word: 'hello', confidence: 0.1 },
    ]);
  });

  it('keeps the earlier frozen class on ties and respects count bounds', () => {
    const probs = probabilitiesWith([
      [2, 0.25],
      [5, 0.25],
      [9, 0.25],
      [12, 0.25],
    ]);
    expect(rankWordCandidates(probs, 3).map((c) => c.word)).toEqual([
      'please',
      'where',
      'go',
    ]);
    expect(rankWordCandidates(probs, 0)).toEqual([]);
    expect(rankWordCandidates(probs, 999)).toHaveLength(WORD_CLASSES.length);
  });

  it('rejects malformed probability vectors', () => {
    expect(() => rankWordCandidates([0.5])).toThrow(
      /word probabilities must have 20 values/,
    );
    const bad = probabilitiesWith([]);
    bad[3] = Number.NaN;
    expect(() => rankWordCandidates(bad)).toThrow(
      /word probabilities\[3\] must be finite/,
    );
  });
});

describe('word probability smoothing', () => {
  it('averages only the most recent window and does not mutate history', () => {
    const a = probabilitiesWith([[0, 1]]);
    const b = probabilitiesWith([[1, 1]]);
    const c = probabilitiesWith([[2, 1]]);
    let history: number[][] = [];
    history = pushWordProbabilities(history, a, 2);
    history = pushWordProbabilities(history, b, 2);
    history = pushWordProbabilities(history, c, 2);
    expect(history).toHaveLength(2);
    const averaged = averageWordProbabilities(history);
    expect(averaged?.[1]).toBeCloseTo(0.5);
    expect(averaged?.[2]).toBeCloseTo(0.5);
    expect(averaged?.[0]).toBe(0);

    const original = [a];
    pushWordProbabilities(original, b, 2);
    expect(original).toHaveLength(1);
    expect(original[0]).toBe(a);
    expect(averageWordProbabilities([])).toBeNull();
  });

  it('rejects invalid windows and frames', () => {
    const probs = probabilitiesWith([[0, 1]]);
    expect(() => pushWordProbabilities([], probs, 0)).toThrow(
      /positive integer/,
    );
    expect(() => pushWordProbabilities([], [1])).toThrow(
      /word probabilities must have 20 values/,
    );
  });
});

describe('wordLabel', () => {
  it('keeps frozen class keys and displays thankyou as two words', () => {
    expect(WORD_CLASSES).toContain('thankyou');
    expect(wordLabel('thankyou')).toBe('thank you');
    expect(wordLabel('hello')).toBe('hello');
    for (const word of WORD_CLASSES) {
      expect(wordLabel(word)).not.toBe('');
    }
  });
});

describe('appendWord', () => {
  it('adds one separating space without trailing spaces', () => {
    expect(appendWord('', 'hello')).toBe('hello');
    expect(appendWord('hello', 'thank you')).toBe('hello thank you');
    expect(appendWord('hello ', 'no')).toBe('hello no');
    expect(appendWord('hello', '')).toBe('hello');
  });
});
