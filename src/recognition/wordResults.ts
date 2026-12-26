import { WORD_CONFIDENCE_THRESHOLD } from './wordSettings';

export type WordCandidate = {
  word: string;
  confidence: number;
};

function validateProbabilities(
  probabilities: readonly number[],
  classCount: number,
): void {
  if (probabilities.length !== classCount) {
    throw new Error(
      `word probabilities must have ${classCount} values; received ${probabilities.length}`,
    );
  }
  for (let i = 0; i < probabilities.length; i++) {
    const value = probabilities[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new Error(`word probabilities[${i}] must be finite`);
    }
  }
}

/**
 * Return the highest-probability words in descending order. Ties keep the
 * order of the runtime word list from words_config.json.
 */
export function rankWordCandidates(
  probabilities: readonly number[],
  words: readonly string[],
  count = 3,
): WordCandidate[] {
  validateProbabilities(probabilities, words.length);
  const limit = Math.max(0, Math.min(Math.trunc(count), words.length));
  const indexed = words.map((word, index) => ({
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

/** True when a recognised word should be underlined for review. */
export function isLowConfidence(
  confidence: number,
  threshold: number = WORD_CONFIDENCE_THRESHOLD,
): boolean {
  return confidence < threshold;
}
