import { LETTER_CLASSES } from './types';

/** Number of recent frames averaged before choosing a letter. */
export const DECODER_WINDOW = 8;
/** Minimum averaged confidence needed to start/continue holding a letter. */
export const ACCEPT_CONFIDENCE = 0.7;
/** How long a letter must be held before it is appended once. */
export const HOLD_MS = 900;
/** How long without a hand before an automatic space is appended. */
export const NO_HAND_SPACE_MS = 1200;

/**
 * Pure decoder state. `history` holds the last up to 8 probability vectors
 * (oldest first); all other fields are timing/hold flags from the prototype.
 */
export type DecoderState = {
  text: string;
  history: number[][];
  held: string;
  heldSince: number;
  added: boolean;
  noHandSince: number | null;
  spaceAdded: boolean;
};

export type DecoderStepResult = {
  state: DecoderState;
  /** A letter appended on this frame, or ' ' for the no-hand space. */
  accepted?: string;
  /** Highest averaged probability on this frame (0 when no hand). */
  confidence: number;
  /** Highest averaged class on this frame, or null when no hand. */
  letter: string | null;
  /** Hold bar progress in [0, 1]; 1 once the held letter was added. */
  holdProgress: number;
};

export function createDecoderState(text = ''): DecoderState {
  return {
    text,
    history: [],
    held: '',
    heldSince: 0,
    added: false,
    noHandSince: null,
    spaceAdded: false,
  };
}

/** Clear per-frame hold/history/gap state but keep the assembled text. */
export function resetDecoder(state: DecoderState): DecoderState {
  return {
    ...state,
    history: [],
    held: '',
    heldSince: 0,
    added: false,
    noHandSince: null,
    spaceAdded: false,
  };
}

function validateProbabilities(probs: readonly number[]): void {
  if (probs.length !== LETTER_CLASSES.length) {
    throw new Error(
      `probabilities must have ${LETTER_CLASSES.length} values; received ${probs.length}`,
    );
  }
  for (let i = 0; i < probs.length; i++) {
    const value = probs[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new Error(`probabilities[${i}] must be finite`);
    }
  }
}

export type AveragedLetter = {
  letter: string;
  confidence: number;
};

/**
 * Append one probability vector to the smoothing window, keeping only the
 * last DECODER_WINDOW frames (oldest first). Pure: copies the frames.
 */
export function pushProbabilityFrame(
  history: readonly (readonly number[])[],
  probs: readonly number[],
): number[][] {
  const values = Array.from(probs);
  validateProbabilities(values);
  const next = history.map((frame) => Array.from(frame));
  next.push(values);
  if (next.length > DECODER_WINDOW) next.shift();
  return next;
}

/**
 * Average the probability frames (oldest first) and return the highest class.
 * Ties keep the earlier class in frozen order. Returns null for no frames.
 */
export function averagedLetter(
  history: readonly (readonly number[])[],
): AveragedLetter | null {
  if (history.length === 0) return null;

  const average = new Array<number>(LETTER_CLASSES.length).fill(0);
  for (const probs of history) {
    if (probs.length !== LETTER_CLASSES.length) {
      throw new Error(
        `probability frames must have ${LETTER_CLASSES.length} values; received ${probs.length}`,
      );
    }
    for (let i = 0; i < average.length; i++) {
      const value = probs[i];
      if (value === undefined || !Number.isFinite(value)) {
        throw new Error(`probability frame value at index ${i} must be finite`);
      }
      average[i] = (average[i] ?? 0) + value;
    }
  }

  const count = history.length;
  let bestIndex = 0;
  let confidence = (average[0] ?? 0) / count;
  for (let i = 1; i < average.length; i++) {
    const value = (average[i] ?? 0) / count;
    if (value > confidence) {
      confidence = value;
      bestIndex = i;
    }
  }
  const letter = LETTER_CLASSES[bestIndex];
  if (letter === undefined) throw new Error('letter classes are empty');
  return { letter, confidence };
}

export type DecoderStepOptions = {
  /**
   * Hand is present but moving: reset the hold without treating it as "no
   * hand" (so moving around does not add a space or lock a letter).
   */
  moving?: boolean;
  /**
   * Hand is present but is not a valid letter gesture (for example an open,
   * spread hand): reset the hold and add neither a letter nor a space.
   */
  rejected?: boolean;
};

/**
 * Advance the decoder by one video frame.
 *
 * Mirrors legacy/ishara.html:
 * - average the last 8 probability vectors, take the highest class;
 * - when confidence >= 0.7, hold the same class for 0.9 s, then append it
 *   once; a repeat needs the hold to change (different shape or drop below
 *   the threshold);
 * - with no hand, after 1.2 s append a space unless text is empty or already
 *   ends in a space.
 *
 * Pure: does not mutate `state` or `probs`. `probs` must be 24 finite values
 * in frozen class order, or null when no usable hand is visible.
 */
export function step(
  state: DecoderState,
  probs: number[] | null,
  nowMs: number,
  options: DecoderStepOptions = {},
): DecoderStepResult {
  if (!Number.isFinite(nowMs)) {
    throw new Error('nowMs must be finite');
  }

  if (options.moving || options.rejected) {
    const nextState: DecoderState = {
      text: state.text,
      history: [],
      held: '',
      heldSince: 0,
      added: false,
      noHandSince: null,
      spaceAdded: false,
    };
    return {
      state: nextState,
      confidence: 0,
      letter: null,
      holdProgress: 0,
    };
  }

  if (probs === null) {
    const noHandSince = state.noHandSince ?? nowMs;
    const spaceAdded = state.noHandSince === null ? false : state.spaceAdded;
    let text = state.text;
    let accepted: string | undefined;

    if (
      nowMs - noHandSince > NO_HAND_SPACE_MS &&
      text !== '' &&
      !text.endsWith(' ') &&
      !spaceAdded
    ) {
      text = `${text} `;
      accepted = ' ';
    }

    const nextState: DecoderState = {
      text,
      history: [],
      held: '',
      heldSince: 0,
      added: false,
      noHandSince,
      spaceAdded: accepted === ' ' ? true : spaceAdded,
    };

    return {
      state: nextState,
      ...(accepted === undefined ? {} : { accepted }),
      confidence: 0,
      letter: null,
      holdProgress: 0,
    };
  }

  const history = pushProbabilityFrame(state.history, probs);
  const smoothed = averagedLetter(history);
  const letter = smoothed?.letter ?? '';
  const confidence = smoothed?.confidence ?? 0;

  let held = state.held;
  let heldSince = state.heldSince;
  let added = state.added;
  let text = state.text;
  let accepted: string | undefined;
  let holdProgress = 0;

  if (confidence >= ACCEPT_CONFIDENCE) {
    if (letter !== state.held) {
      held = letter;
      heldSince = nowMs;
      added = false;
    }
    const part = Math.min(1, Math.max(0, (nowMs - heldSince) / HOLD_MS));
    holdProgress = added ? 1 : part;
    if (part >= 1 && !added) {
      text = `${state.text}${letter}`;
      added = true;
      accepted = letter;
      holdProgress = 1;
    }
  } else {
    held = '';
    heldSince = 0;
    added = false;
  }

  const nextState: DecoderState = {
    text,
    history,
    held,
    heldSince,
    added,
    noHandSince: null,
    spaceAdded: false,
  };

  return {
    state: nextState,
    ...(accepted === undefined ? {} : { accepted }),
    confidence,
    letter,
    holdProgress,
  };
}

/** Button helpers: they edit text only and leave decoder timing unchanged. */
export function deleteLastCharacter(state: DecoderState): DecoderState {
  if (state.text === '') return state;
  return { ...state, text: state.text.slice(0, -1) };
}

export function appendSpace(state: DecoderState): DecoderState {
  return { ...state, text: `${state.text} ` };
}

export function clearText(state: DecoderState): DecoderState {
  if (state.text === '') return state;
  return { ...state, text: '' };
}
