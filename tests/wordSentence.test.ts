import { describe, expect, it } from 'vitest';
import type { WordCandidate } from '../src/recognition/wordResults';
import {
  appendSentenceWord,
  clearSentence,
  otherCandidates,
  selectSentenceAlternative,
  sentenceText,
  undoLastWord,
} from '../src/recognition/wordSentence';

const WAKE: WordCandidate[] = [
  { word: 'wake', confidence: 0.55 },
  { word: 'look', confidence: 0.25 },
  { word: 'listen', confidence: 0.15 },
];

const FIRST: WordCandidate[] = [
  { word: 'thankyou', confidence: 0.9 },
  { word: 'hello', confidence: 0.05 },
  { word: 'please', confidence: 0.03 },
];

describe('word sentence tokens', () => {
  it('auto-appends the top guess with all three candidates', () => {
    const tokens = appendSentenceWord([], WAKE);
    expect(tokens).toHaveLength(1);
    expect(tokens[0]).toMatchObject({ word: 'wake', confidence: 0.55 });
    expect(tokens[0]?.candidates).toEqual(WAKE);
    expect(tokens[0]?.candidates).not.toBe(WAKE);
    expect(tokens[0]?.candidates[0]).not.toBe(WAKE[0]);
    expect(appendSentenceWord([], [])).toEqual([]);
  });

  it('reveals the other top guesses and replaces the sentence word', () => {
    let tokens = appendSentenceWord([], WAKE);
    expect(otherCandidates(tokens[0]!)).toEqual([
      { word: 'look', confidence: 0.25 },
      { word: 'listen', confidence: 0.15 },
    ]);

    tokens = selectSentenceAlternative(tokens, 0, 'listen');
    expect(tokens[0]).toMatchObject({ word: 'listen', confidence: 0.15 });
    expect(tokens[0]?.candidates).toHaveLength(3);
    expect(otherCandidates(tokens[0]!)).toEqual([
      { word: 'wake', confidence: 0.55 },
      { word: 'look', confidence: 0.25 },
    ]);
  });

  it('does not block the next sign after a correction', () => {
    let tokens = appendSentenceWord([], WAKE);
    tokens = selectSentenceAlternative(tokens, 0, 'listen');
    tokens = appendSentenceWord(tokens, FIRST);
    expect(tokens.map((token) => token.word)).toEqual(['listen', 'thankyou']);
    expect(sentenceText(tokens)).toBe('listen / hear thank you');
  });

  it('supports undo and clear without mutating the original sentence', () => {
    const tokens = appendSentenceWord(appendSentenceWord([], FIRST), WAKE);
    const undone = undoLastWord(tokens);
    expect(undone.map((token) => token.word)).toEqual(['thankyou']);
    expect(tokens).toHaveLength(2);
    expect(undoLastWord([])).toEqual([]);
    expect(clearSentence()).toEqual([]);
  });

  it('displays every alias while keeping model keys', () => {
    const aliases = ['wake', 'listen', 'look', 'mouth', 'pen', 'thankyou'];
    let tokens = clearSentence();
    for (const word of aliases) {
      tokens = appendSentenceWord(tokens, [
        { word, confidence: 0.8 },
        { word: 'hello', confidence: 0.1 },
        { word: 'bye', confidence: 0.05 },
      ]);
    }
    expect(tokens.map((token) => token.word)).toEqual(aliases);
    expect(sentenceText(tokens)).toBe(
      'wake / awake listen / hear look / see mouth / lips pen / pencil thank you',
    );
  });

  it('validates replacement indexes and candidate words', () => {
    const tokens = appendSentenceWord([], WAKE);
    expect(() => selectSentenceAlternative(tokens, 5, 'wake')).toThrow(
      RangeError,
    );
    expect(() => selectSentenceAlternative(tokens, 0, 'zebra')).toThrow(
      /not an alternative/,
    );
  });
});
