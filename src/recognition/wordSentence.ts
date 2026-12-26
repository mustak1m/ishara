import type { WordCandidate } from './wordResults';
import { wordLabel } from './wordTypes';

export type SentenceWord = {
  /** Model class key, for example "thankyou". */
  word: string;
  /** Confidence of the currently selected guess. */
  confidence: number;
  /** Top three candidates from this sign (highest first). */
  candidates: readonly WordCandidate[];
};

/**
 * Append the top candidate for a completed sign. Returns a new array so
 * callers can safely keep React state immutable.
 */
export function appendSentenceWord(
  tokens: readonly SentenceWord[],
  candidates: readonly WordCandidate[],
): SentenceWord[] {
  const top = candidates[0];
  if (top === undefined) return [...tokens];
  return [
    ...tokens,
    {
      word: top.word,
      confidence: top.confidence,
      candidates: candidates.map((candidate) => ({ ...candidate })),
    },
  ];
}

/** Remove the last word from the sentence. */
export function undoLastWord(tokens: readonly SentenceWord[]): SentenceWord[] {
  return tokens.length === 0 ? [...tokens] : tokens.slice(0, -1);
}

/** Remove every word from the sentence. */
export function clearSentence(): SentenceWord[] {
  return [];
}

/** The other two top guesses for a low-confidence word. */
export function otherCandidates(token: SentenceWord): WordCandidate[] {
  return token.candidates.filter((candidate) => candidate.word !== token.word);
}

/** Replace one sentence word with another of its top-three guesses. */
export function selectSentenceAlternative(
  tokens: readonly SentenceWord[],
  index: number,
  word: string,
): SentenceWord[] {
  const token = tokens[index];
  if (token === undefined || !Number.isInteger(index) || index < 0) {
    throw new RangeError(`sentence word index out of range: ${index}`);
  }
  const candidate = token.candidates.find((entry) => entry.word === word);
  if (candidate === undefined) {
    throw new Error(
      `word ${JSON.stringify(word)} is not an alternative for ${JSON.stringify(token.word)}`,
    );
  }
  return tokens.map((entry, entryIndex) =>
    entryIndex === index
      ? { ...entry, word: candidate.word, confidence: candidate.confidence }
      : entry,
  );
}

/** Display sentence with aliases (for example thankyou -> "thank you"). */
export function sentenceText(tokens: readonly SentenceWord[]): string {
  return tokens.map((token) => wordLabel(token.word)).join(' ');
}
