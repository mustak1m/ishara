import { describe, expect, it } from 'vitest';
import {
  createWordCaptureState,
  meanHandMotion,
  stepWordCapture,
  type WordCaptureOptions,
  type WordCaptureState,
} from '../src/recognition/wordCapture';
import { WORD_FRAME_LENGTH } from '../src/recognition/wordFeatures';

const OPTIONS = {
  pauseLengthMs: 100,
  motionThreshold: 0.01,
  minFrames: 3,
};

function makeFrame(offset = 0): Float32Array {
  const frame = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
  for (let point = 0; point < 21; point++) {
    frame[point * 2] = 0.2 + offset;
    frame[point * 2 + 1] = 0.3 + offset;
  }
  return frame;
}

function feed(
  state: WordCaptureState,
  input: { nowMs: number; frame: Float32Array; hasHand: boolean },
  options: WordCaptureOptions = OPTIONS,
) {
  return stepWordCapture(state, input, options);
}

describe('meanHandMotion', () => {
  it('averages Euclidean movement only over points visible in both frames', () => {
    const a = makeFrame(0);
    const b = makeFrame(0.03);
    expect(meanHandMotion(a, b)).toBeCloseTo(Math.hypot(0.03, 0.03), 6);

    const partial = makeFrame(0);
    partial[0] = Number.NaN;
    const partialNext = makeFrame(0.02);
    partialNext[0] = Number.NaN;
    expect(meanHandMotion(partial, partialNext)).toBeCloseTo(
      Math.hypot(0.02, 0.02),
      6,
    );

    const noOverlap = makeFrame(0);
    noOverlap.fill(Number.NaN);
    expect(meanHandMotion(noOverlap, makeFrame(0.5))).toBe(0);
  });
});

describe('hands-free word capture', () => {
  it('starts when a hand appears and completes once after staying still for the pause', () => {
    let state = createWordCaptureState();
    const frame = makeFrame();

    let result = feed(state, { nowMs: 0, frame, hasHand: true });
    state = result.state;
    expect(result.capturing).toBe(true);
    expect(result.completed).toBeNull();
    expect(state.phase).toBe('capturing');
    expect(state.frames).toHaveLength(1);

    result = feed(state, { nowMs: 40, frame, hasHand: true });
    state = result.state;
    expect(result.completed).toBeNull();

    result = feed(state, { nowMs: 100, frame, hasHand: true });
    state = result.state;
    expect(result.capturing).toBe(false);
    expect(result.completed).toHaveLength(3);
    expect(state.phase).toBe('waiting');

    // A held hand in the waiting phase is not captured a second time.
    result = feed(state, { nowMs: 500, frame, hasHand: true });
    state = result.state;
    expect(result.completed).toBeNull();
    expect(result.capturing).toBe(false);
    expect(state.phase).toBe('waiting');
  });

  it('restarts the stillness timer when the hand moves', () => {
    let state = createWordCaptureState();
    state = feed(state, { nowMs: 0, frame: makeFrame(0), hasHand: true }).state;
    state = feed(state, { nowMs: 50, frame: makeFrame(0.05), hasHand: true }).state;
    let result = feed(state, {
      nowMs: 100,
      frame: makeFrame(0.1),
      hasHand: true,
    });
    state = result.state;
    expect(result.completed).toBeNull();
    expect(state.lastMotionAtMs).toBe(100);

    result = feed(state, { nowMs: 150, frame: makeFrame(0.1), hasHand: true });
    state = result.state;
    expect(result.completed).toBeNull();

    result = feed(state, { nowMs: 200, frame: makeFrame(0.1), hasHand: true });
    expect(result.completed).toHaveLength(5);
  });

  it('completes when hands drop, but ignores drops with too few frames', () => {
    let state = createWordCaptureState();
    state = feed(state, { nowMs: 0, frame: makeFrame(), hasHand: true }).state;
    state = feed(state, { nowMs: 30, frame: makeFrame(), hasHand: true }).state;
    let result = feed(state, {
      nowMs: 60,
      frame: new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN),
      hasHand: false,
    });
    result = feed(result.state, {
      nowMs: 400,
      frame: new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN),
      hasHand: false,
    });
    expect(result.completed).toBeNull();
    expect(result.state.phase).toBe('idle');

    state = feed(createWordCaptureState(), {
      nowMs: 0,
      frame: makeFrame(),
      hasHand: true,
    }).state;
    state = feed(state, { nowMs: 30, frame: makeFrame(), hasHand: true }).state;
    state = feed(state, { nowMs: 60, frame: makeFrame(), hasHand: true }).state;
    result = feed(state, {
      nowMs: 90,
      frame: new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN),
      hasHand: false,
    });
    expect(result.completed).toBeNull();
    result = feed(result.state, {
      nowMs: 400,
      frame: new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN),
      hasHand: false,
    });
    expect(result.completed).toHaveLength(3);
    expect(result.state).toEqual(createWordCaptureState());

    const idle = createWordCaptureState();
    const stillIdle = feed(idle, {
      nowMs: 100,
      frame: new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN),
      hasHand: false,
    });
    expect(stillIdle.state).toBe(idle);
    expect(stillIdle.completed).toBeNull();
  });

  it('keeps one sign through a brief loss and trims the final pause', () => {
    let state = createWordCaptureState();
    for (let i = 0; i < 6; i++) {
      state = feed(state, { nowMs: i * 10, frame: makeFrame(i * 0.05), hasHand: true }).state;
    }
    state = feed(state, {
      nowMs: 60,
      frame: new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN),
      hasHand: false,
    }).state;
    expect(state.phase).toBe('capturing');
    let completed = null;
    for (let t = 70; completed === null && t < 400; t += 10) {
      const result = feed(state, { nowMs: t, frame: makeFrame(0.25), hasHand: true });
      state = result.state;
      completed = result.completed;
    }
    expect(completed).toHaveLength(9);
  });

  it('lets the next sign start after a drop or fresh movement without blocking', () => {
    let state = createWordCaptureState();
    state = feed(state, { nowMs: 0, frame: makeFrame(), hasHand: true }).state;
    state = feed(state, { nowMs: 40, frame: makeFrame(), hasHand: true }).state;
    state = feed(state, { nowMs: 100, frame: makeFrame(), hasHand: true }).state;
    expect(state.phase).toBe('waiting');

    // Movement starts sign two immediately.
    let result = feed(state, {
      nowMs: 200,
      frame: makeFrame(0.2),
      hasHand: true,
    });
    state = result.state;
    expect(result.capturing).toBe(true);
    expect(state.phase).toBe('capturing');
    expect(state.frames).toHaveLength(1);
    state = feed(state, {
      nowMs: 240,
      frame: makeFrame(0.2),
      hasHand: true,
    }).state;
    result = feed(state, {
      nowMs: 300,
      frame: makeFrame(0.2),
      hasHand: true,
    });
    expect(result.completed).toHaveLength(3);

    // Dropping the hands then showing them again also starts a new sign.
    state = feed(result.state, {
      nowMs: 310,
      frame: new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN),
      hasHand: false,
    }).state;
    expect(state.phase).toBe('idle');
    result = feed(state, { nowMs: 320, frame: makeFrame(), hasHand: true });
    expect(result.capturing).toBe(true);
    expect(result.state.frames).toHaveLength(1);
  });

  it('is pure, copies frames and validates inputs', () => {
    const idle = createWordCaptureState();
    const frame = makeFrame();
    const first = feed(idle, { nowMs: 0, frame, hasHand: true });
    expect(idle.frames).toHaveLength(0);
    expect(idle.previous).toBeNull();
    expect(first.state.frames[0]).not.toBe(frame);
    expect(first.state.frames[0]).toEqual(frame);

    expect(() =>
      feed(idle, { nowMs: 0, frame: new Float32Array(10), hasHand: true }),
    ).toThrow(/word frame must have 98 values/);
    expect(() =>
      feed(idle, { nowMs: Number.NaN, frame, hasHand: true }),
    ).toThrow(/nowMs must be a finite number/);
    expect(() =>
      feed(idle, { nowMs: 0, frame, hasHand: true }, { pauseLengthMs: 0 }),
    ).toThrow(/pauseLengthMs/);
    expect(() =>
      feed(idle, { nowMs: 0, frame, hasHand: true }, { motionThreshold: -1 }),
    ).toThrow(/motionThreshold/);
    expect(() =>
      feed(idle, { nowMs: 0, frame, hasHand: true }, { minFrames: 0 }),
    ).toThrow(/minFrames/);
  });
});
