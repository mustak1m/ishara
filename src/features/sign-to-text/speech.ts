export const SPEECH_LANGUAGE = 'en-US';
export const SPEECH_RATE = 0.9;

export type SpeechSynthesisLike = {
  speak(utterance: SpeechSynthesisUtterance): void;
  cancel(): void;
};

export type UtteranceFactory = (text: string) => SpeechSynthesisUtterance;

export type BrowserSpeech = {
  synth: SpeechSynthesisLike;
  createUtterance: UtteranceFactory;
};

/**
 * Browser speech output adapter, or null when Web Speech synthesis is not
 * available (for example server rendering, tests or unsupported browsers).
 */
export function getBrowserSpeech(): BrowserSpeech | null {
  if (
    typeof window === 'undefined' ||
    !('speechSynthesis' in window) ||
    typeof SpeechSynthesisUtterance === 'undefined'
  ) {
    return null;
  }
  return {
    synth: window.speechSynthesis,
    createUtterance: (text) => new SpeechSynthesisUtterance(text),
  };
}

/** Cancel any queued or current speech without throwing. */
export function cancelSpeech(synth: SpeechSynthesisLike): void {
  try {
    synth.cancel();
  } catch {
    // Speech output is optional; never let a synthesis failure break signing.
  }
}

/**
 * Speak a short piece of recognised text (one letter or a status phrase).
 * Cancels earlier queued speech so letters are heard immediately instead of
 * building a lagging queue. Returns false for empty text or synthesis errors.
 */
export function speakText(
  text: string,
  synth: SpeechSynthesisLike,
  createUtterance: UtteranceFactory = (value) => new SpeechSynthesisUtterance(value),
): boolean {
  const trimmed = text.trim();
  if (trimmed === '') return false;
  try {
    synth.cancel();
    const utterance = createUtterance(trimmed);
    utterance.lang = SPEECH_LANGUAGE;
    utterance.rate = SPEECH_RATE;
    synth.speak(utterance);
    return true;
  } catch {
    return false;
  }
}
