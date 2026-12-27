import { describe, expect, it } from 'vitest';
import {
  ACCEPT_CONFIDENCE,
  appendSpace,
  averagedLetter,
  clearText,
  createDecoderState,
  DECODER_WINDOW,
  deleteLastCharacter,
  HOLD_MS,
  NO_HAND_SPACE_MS,
  pushProbabilityFrame,
  resetDecoder,
  step,
  type DecoderState,
} from '../src/recognition/decoder';
import { LETTER_CLASSES } from '../src/recognition/types';

const A = LETTER_CLASSES.indexOf('A');
const B = LETTER_CLASSES.indexOf('B');

function probs(letterIndex: number, confidence: number): number[] {
  const values = new Array<number>(LETTER_CLASSES.length).fill(0);
  values[letterIndex] = confidence;
  return values;
}

function uniform(value: number): number[] {
  return new Array<number>(LETTER_CLASSES.length).fill(value);
}

function feed(
  state: DecoderState,
  values: number[] | null,
  times: number[],
): { state: DecoderState; accepted: Array<string | undefined>; letters: Array<string | null>; confidences: number[] } {
  let current = state;
  const accepted: Array<string | undefined> = [];
  const letters: Array<string | null> = [];
  const confidences: number[] = [];
  for (const time of times) {
    const result = step(current, values, time);
    current = result.state;
    accepted.push(result.accepted);
    letters.push(result.letter);
    confidences.push(result.confidence);
  }
  return { state: current, accepted, letters, confidences };
}

describe('decoder constants', () => {
  it('keeps the prototype thresholds', () => {
    expect(DECODER_WINDOW).toBe(8);
    expect(ACCEPT_CONFIDENCE).toBe(0.7);
    expect(HOLD_MS).toBe(900);
    expect(NO_HAND_SPACE_MS).toBe(1200);
  });
});

describe('8-frame averaging', () => {
  it('averages the last 8 probability vectors and drops the oldest frame', () => {
    let state = createDecoderState();

    for (let i = 0; i < 4; i++) {
      const result = step(state, probs(A, 0.8), 100 * (i + 1));
      state = result.state;
      expect(result.letter).toBe('A');
      expect(result.confidence).toBeCloseTo(0.8, 12);
    }
    for (let i = 0; i < 4; i++) {
      const result = step(state, probs(B, 0.6), 500 + 100 * i);
      state = result.state;
    }

    // Four A at 0.8 plus four B at 0.6: A average 0.4 > B average 0.3.
    expect(state.history).toHaveLength(8);
    let result = step(state, probs(B, 0.6), 900);
    state = result.state;
    // Now 3 A + 5 B in the window: A 0.3, B 0.375 -> B wins.
    expect(result.letter).toBe('B');
    expect(result.confidence).toBeCloseTo(0.375, 12);

    for (let i = 0; i < 3; i++) {
      result = step(state, probs(B, 0.6), 1000 + 100 * i);
      state = result.state;
    }
    expect(state.history).toHaveLength(8);
    expect(state.history.every((frame) => frame[B] === 0.6 && frame[A] === 0)).toBe(true);
    expect(result.letter).toBe('B');
    expect(result.confidence).toBeCloseTo(0.6, 12);
  });

  it('breaks ties in frozen class order (first index wins)', () => {
    let state = createDecoderState();
    for (let i = 0; i < 4; i++) {
      state = step(state, probs(A, 0.5), i * 10).state;
    }
    let last = step(state, probs(B, 0.5), 40);
    state = last.state;
    for (let i = 1; i < 4; i++) {
      last = step(state, probs(B, 0.5), 40 + i * 10);
      state = last.state;
    }
    // Four A at 0.5 and four B at 0.5 average to 0.25 each; A is first.
    expect(last.letter).toBe('A');
    expect(last.confidence).toBeCloseTo(0.25, 12);
  });
});

describe('hold to accept', () => {
  it('accepts once after confidence >= 0.7 held for 0.9 s', () => {
    let state = createDecoderState();
    let result = step(state, probs(A, 0.8), 1000);
    state = result.state;

    expect(result.letter).toBe('A');
    expect(result.confidence).toBeCloseTo(0.8, 12);
    expect(result.holdProgress).toBe(0);
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('');

    result = step(state, probs(A, 0.8), 1450);
    state = result.state;
    expect(result.holdProgress).toBeCloseTo(0.5, 12);
    expect(result.accepted).toBeUndefined();

    result = step(state, probs(A, 0.8), 1899);
    state = result.state;
    expect(result.holdProgress).toBeCloseTo(899 / 900, 12);
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('');

    result = step(state, probs(A, 0.8), 1900);
    state = result.state;
    expect(result.accepted).toBe('A');
    expect(result.holdProgress).toBe(1);
    expect(result.state.text).toBe('A');
    expect(result.state.added).toBe(true);

    // Still held: progress stays full and it is not added a second time.
    result = step(state, probs(A, 0.8), 2500);
    expect(result.accepted).toBeUndefined();
    expect(result.holdProgress).toBe(1);
    expect(result.state.text).toBe('A');
  });

  it('accepts at the 0.7 threshold exactly', () => {
    let state = createDecoderState();
    state = step(state, probs(A, 0.7), 0).state;
    const result = step(state, probs(A, 0.7), 900);
    expect(result.confidence).toBeCloseTo(0.7, 12);
    expect(result.accepted).toBe('A');
  });

  it('resets the hold timer when confidence drops below 0.7', () => {
    let state = step(createDecoderState(), probs(A, 0.8), 0).state;
    const dropped = step(state, uniform(0.5), 500);
    state = dropped.state;

    // Average: A (0.8 + 0.5) / 2 = 0.65; other classes 0.5.
    expect(dropped.confidence).toBeCloseTo(0.65, 12);
    expect(dropped.letter).toBe('A');
    expect(dropped.accepted).toBeUndefined();
    expect(dropped.holdProgress).toBe(0);
    expect(dropped.state.held).toBe('');
    expect(dropped.state.added).toBe(false);

    // Even a long hold at insufficient confidence adds nothing.
    const stillLow = feed(state, uniform(0.5), [1000, 5000]);
    expect(stillLow.accepted).toEqual([undefined, undefined]);
    expect(stillLow.state.text).toBe('');
  });

  it('needs a change of shape before repeating the same letter', () => {
    let state = createDecoderState();
    state = step(state, probs(A, 0.9), 0).state;
    let result = step(state, probs(A, 0.9), 900);
    expect(result.accepted).toBe('A');
    state = result.state;

    // Keep holding A: no repeat.
    result = step(state, probs(A, 0.9), 2000);
    expect(result.accepted).toBeUndefined();
    state = result.state;

    // Switch to B: 7 frames push B above 0.7 and start its hold.
    for (let i = 0; i < 7; i++) {
      state = step(state, probs(B, 0.9), 2010 + i * 100).state;
    }
    expect(state.held).toBe('B');
    // Hold B for 0.9 s from its first above-threshold frame (2610).
    result = step(state, probs(B, 0.9), 3510);
    expect(result.accepted).toBe('B');
    state = result.state;
    expect(result.state.text).toBe('AB');

    // Switch back to A: 7 frames push A above 0.7 and start a new hold.
    for (let i = 0; i < 7; i++) {
      state = step(state, probs(A, 0.9), 3610 + i * 100).state;
    }
    expect(state.held).toBe('A');
    result = step(state, probs(A, 0.9), 5110);
    expect(result.accepted).toBe('A');
    expect(result.state.text).toBe('ABA');
  });

  it('does not accept a moving hand, even while the MLP is confident', () => {
    let state = createDecoderState('AB');
    let result = step(state, probs(A, 0.9), 0);
    state = result.state;
    expect(state.held).toBe('A');

    result = step(state, null, 400, { moving: true });
    expect(result.letter).toBeNull();
    expect(result.confidence).toBe(0);
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('AB');
    expect(result.state.history).toEqual([]);
    expect(result.state.held).toBe('');
    expect(result.state.noHandSince).toBeNull();

    // Moving for longer than the no-hand space timeout still adds no space.
    result = step(result.state, null, 5000, { moving: true });
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('AB');

    // Once still again it needs a fresh hold before adding anything.
    result = step(result.state, probs(A, 0.9), 5100);
    expect(result.accepted).toBeUndefined();
    expect(result.state.history).toHaveLength(1);
  });

  it('does not accept an open-hand gesture or add a space for it', () => {
    let state = createDecoderState('AB');
    let result = step(state, probs(A, 0.9), 0);
    result = step(result.state, probs(A, 0.9), 400, { rejected: true });
    expect(result.letter).toBeNull();
    expect(result.confidence).toBe(0);
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('AB');
    expect(result.state.history).toEqual([]);
    expect(result.state.held).toBe('');
    expect(result.state.noHandSince).toBeNull();

    result = step(result.state, null, 5000, { rejected: true });
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('AB');
  });

  it('restarts the hold timer when a different letter becomes the top class', () => {
    let state = createDecoderState();
    state = step(state, probs(A, 0.8), 0).state;
    expect(state.held).toBe('A');

    // Craft a window/held state where B is already the accepted top class at
    // >= 0.7 while the hold timer still belongs to A.
    const crafted: DecoderState = {
      ...state,
      history: [probs(B, 0.9)],
      held: 'A',
      heldSince: 0,
      added: false,
      text: '',
    };
    const result = step(crafted, probs(B, 0.9), 100);

    expect(result.letter).toBe('B');
    expect(result.holdProgress).toBe(0);
    expect(result.accepted).toBeUndefined();
    expect(result.state.held).toBe('B');
    expect(result.state.heldSince).toBe(100);
    expect(result.state.added).toBe(false);
  });
});

describe('no-hand spacing', () => {
  it('adds one space after more than 1.2 s without a hand', () => {
    let state = createDecoderState('AB');
    let result = step(state, null, 1000);
    state = result.state;
    expect(result.letter).toBeNull();
    expect(result.confidence).toBe(0);
    expect(result.holdProgress).toBe(0);
    expect(result.accepted).toBeUndefined();
    expect(state.noHandSince).toBe(1000);

    result = step(state, null, 1000 + NO_HAND_SPACE_MS);
    state = result.state;
    expect(result.accepted).toBeUndefined();
    expect(state.text).toBe('AB');

    result = step(state, null, 1000 + NO_HAND_SPACE_MS + 1);
    state = result.state;
    expect(result.accepted).toBe(' ');
    expect(state.text).toBe('AB ');
    expect(state.spaceAdded).toBe(true);

    result = step(state, null, 9000);
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('AB ');
  });

  it('never adds a space into empty text or after an existing space', () => {
    let empty = createDecoderState('');
    empty = step(empty, null, 0).state;
    let result = step(empty, null, 5000);
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('');

    let trailing = createDecoderState('A ');
    trailing = step(trailing, null, 0).state;
    result = step(trailing, null, 5000);
    expect(result.accepted).toBeUndefined();
    expect(result.state.text).toBe('A ');
  });

  it('clears history and hold state when the hand disappears', () => {
    let state = createDecoderState();
    for (let i = 0; i < 7; i++) {
      state = step(state, probs(A, 0.8), i * 10).state;
    }
    const gone = step(state, null, 100);
    expect(gone.state.history).toEqual([]);
    expect(gone.state.held).toBe('');
    expect(gone.state.added).toBe(false);
    expect(gone.letter).toBeNull();

    // Next hand frame starts a fresh one-frame window.
    const back = step(gone.state, probs(B, 0.6), 200);
    expect(back.state.history).toHaveLength(1);
    expect(back.letter).toBe('B');
    expect(back.confidence).toBeCloseTo(0.6, 12);
  });

  it('resets the no-hand timer when a hand reappears', () => {
    let state = createDecoderState('A');
    state = step(state, null, 0).state;
    let result = step(state, probs(A, 0.1), 500);
    state = result.state;
    expect(state.noHandSince).toBeNull();
    expect(state.text).toBe('A');

    state = step(state, null, 600).state;
    expect(state.noHandSince).toBe(600);
    result = step(state, null, 1799);
    expect(result.accepted).toBeUndefined();
    result = step(result.state, null, 1801);
    expect(result.accepted).toBe(' ');
    expect(result.state.text).toBe('A ');
  });
});

describe('decoder purity and helpers', () => {
  it('does not mutate state or input probabilities', () => {
    const state = createDecoderState('X');
    const values = probs(A, 0.8);
    const stateSnapshot = JSON.stringify(state);
    const valuesSnapshot = [...values];

    const result = step(state, values, 100);

    expect(JSON.stringify(state)).toBe(stateSnapshot);
    expect(values).toEqual(valuesSnapshot);
    expect(result.state.history[0]).not.toBe(values);

    result.state.history[0]![0] = 99;
    expect(values[A]).toBe(0.8);
  });

  it('rejects bad probabilities and timestamps', () => {
    const state = createDecoderState();
    expect(() => step(state, new Array<number>(23).fill(0), 0)).toThrow(
      /probabilities must have 24 values; received 23/,
    );
    expect(() => step(state, [Number.NaN, ...uniform(0).slice(1)], 0)).toThrow(
      /probabilities\[0\] must be finite/,
    );
    expect(() => step(state, probs(A, 0.8), Number.NaN)).toThrow(/nowMs must be finite/);
  });

  it('resets per-frame data while preserving text', () => {
    let state = createDecoderState('HELLO');
    state = step(state, probs(A, 0.8), 0).state;
    state = step(state, null, 100).state;

    const reset = resetDecoder(state);
    expect(reset.text).toBe('HELLO');
    expect(reset.history).toEqual([]);
    expect(reset.held).toBe('');
    expect(reset.added).toBe(false);
    expect(reset.noHandSince).toBeNull();
    expect(reset.spaceAdded).toBe(false);
  });

  it('supports Delete, Space and Clear without touching decoder state', () => {
    let state = createDecoderState('AB');
    state = step(state, probs(A, 0.8), 100).state;

    const deleted = deleteLastCharacter(state);
    expect(deleted.text).toBe('A');
    expect(deleted.history).toBe(state.history);
    expect(deleteLastCharacter(createDecoderState())).toEqual(createDecoderState());

    expect(appendSpace(deleted).text).toBe('A ');

    const cleared = clearText(state);
    expect(cleared.text).toBe('');
    expect(cleared.history).toBe(state.history);
    expect(clearText(createDecoderState())).toEqual(createDecoderState());
  });
});

describe('shared 8-frame smoothing helpers', () => {
  it('keeps only the last 8 probability frames and copies inputs', () => {
    let history: number[][] = [];
    const frames: number[][] = [];
    for (let i = 0; i < 10; i++) {
      const frame = probs(A, i / 10);
      frames.push(frame);
      history = pushProbabilityFrame(history, frame);
    }

    expect(history).toHaveLength(8);
    expect(history.map((frame) => frame[A])).toEqual([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);
    expect(history.every((frame) => frame.length === LETTER_CLASSES.length)).toBe(true);

    frames[3]![A] = 99;
    expect(history[1]![A]).toBe(0.3);

    const base = [probs(A, 0.8)];
    const next = pushProbabilityFrame(base, probs(B, 0.2));
    expect(base).toHaveLength(1);
    expect(next).toHaveLength(2);
    expect(next[0]).not.toBe(base[0]);
    expect(next[1]).not.toBe(base[0]);
  });

  it('averages frames, picks the highest class and returns null when empty', () => {
    expect(averagedLetter([])).toBeNull();

    const average = averagedLetter([probs(A, 0.6), probs(B, 0.8)]);
    expect(average?.letter).toBe('B');
    expect(average?.confidence).toBeCloseTo(0.4, 12);
  });

  it('breaks averaged ties in frozen class order', () => {
    const average = averagedLetter([probs(A, 0.5), probs(B, 0.5)]);
    expect(average?.letter).toBe('A');
    expect(average?.confidence).toBeCloseTo(0.25, 12);
  });

  it('validates frames and probability values', () => {
    expect(() => pushProbabilityFrame([], new Array<number>(23).fill(0))).toThrow(
      /probabilities must have 24 values; received 23/,
    );
    expect(() => pushProbabilityFrame([], uniform(Number.NaN))).toThrow(
      /probabilities\[0\] must be finite/,
    );
    expect(() => averagedLetter([[0, 1]])).toThrow(
      /probability frames must have 24 values; received 2/,
    );
    const nanFrame = uniform(0);
    nanFrame[0] = Number.NaN;
    expect(() => averagedLetter([nanFrame])).toThrow(
      /probability frame value at index 0 must be finite/,
    );
  });
});
