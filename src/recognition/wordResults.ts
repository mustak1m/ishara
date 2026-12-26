import { WORD_CLASSES } from './wordTypes';

/** Number of recent word probability vectors averaged for display. */
export const WORD_SMOOTHING_WINDOW = 4;

export type WordCandidate = {
  word: string;
  confidence: number;
};

function validateProbabilities(
  probabilities: readonly number[],
  classes: number = WORD_CLASSES.length,
): void {
  if (probabilities.length !== classes) {
    throw new Error(
      `word probabilities must have ${classes} values; received ${probabilities.length}`,
    );
  }
  for (let i = 0; i < probabilities.length; i++) {
    const value = probabilities[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new Error(`word probabilities[${i}] must be finite`);
    }
  }
}

/** Push one probability vector, keeping the last `window` frames (oldest first). */
export function pushWordProbabilities(
  history: readonly (readonly number[])[],
  probabilities: readonly number[],
  window: number = WORD_SMOOTHING_WINDOW,
): number[][] {
  if (!Number.isInteger(window) || window <= 0) {
    throw new Error('word smoothing window must be a positive integer');
  }
  validateProbabilities(probabilities);
  const next = history.map((frame) => Array.from(frame));
  next.push(Array.from(probabilities));
  while (next.length > window) next.shift();
  return next;
}

/** Average the probability frames (oldest first), or null when empty. */
export function averageWordProbabilities(
  history: readonly (readonly number[])[],
): number[] | null {
  if (history.length === 0) return null;
  const average = new Array<number>(WORD_CLASSES.length).fill(0);
  for (const frame of history) {
    validateProbabilities(frame);
    for (let i = 0; i < average.length; i++) {
      average[i] = (average[i] ?? 0) + (frame[i] ?? 0);
    }
  }
  return average.map((value) => value / history.length);
}

/**
 * Return the highest-probability words in descending order. Ties keep the
 * frozen class order. Class labels are always taken from WORD_CLASSES.
 */
export function rankWordCandidates(
  probabilities: readonly number[],
  count = 3,
): WordCandidate[] {
  validateProbabilities(probabilities);
  const limit = Math.max(0, Math.min(Math.trunc(count), WORD_CLASSES.length));
  const indexed = WORD_CLASSES.map((word, index) => ({
    word,
    confidence: probabilities[index] ?? 0,
    index,
  }));
  indexed.sort((a, b) => {
    if (b.confidence !== a.confidence) return b.confidence - a.confidence;
    return a.index - b.index;
  });
  return indexed.slice(0, limit).map(({ word, confidence }) => ({
    word,
    confidence,
  }));
}

/** Append a word to the recognised text with a single separating space. */
export function appendWord(text: string, word: string): string {
  if (word === '') return text;
  if (text === '' || text.endsWith(' ')) return `${text}${word}`;
  return `${text} ${word}`;
}
