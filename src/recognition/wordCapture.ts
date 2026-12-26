import {
  WORD_LOST_GRACE_MS,
  WORD_MAX_CAPTURE_MS,
  WORD_TAIL_FRAMES,
  WORD_MIN_CAPTURE_FRAMES,
  WORD_PAUSE_LENGTH_MS,
  WORD_STILLNESS_MOTION,
} from './wordSettings';
import { SIGN_FRAME_LENGTH } from './signFeatures';
import { WORD_FRAME_LENGTH } from './wordTypes';

export type WordCapturePhase = 'idle' | 'capturing' | 'waiting';

/**
 * Pure capture state for one isolated sign.
 *
 * idle: waiting for a hand to appear.
 * capturing: collecting raw frames for the current sign.
 * waiting: just finished because the hand held still; waits for the hand to
 *          move again or drop before starting the next sign, so a held hand
 *          is not captured twice (the next sign is never blocked).
 */
export type WordCaptureState = {
  phase: WordCapturePhase;
  frames: readonly Float32Array[];
  previous: Float32Array | null;
  lastMotionAtMs: number;
  /** Frame count at the last movement; 0 if the hand never moved. */
  movedCount?: number;
  /** When this capture began. */
  startedAtMs?: number;
  /** When the hand was first lost during a capture. */
  lostAtMs?: number;
};

export type WordCaptureFrameInput = {
  nowMs: number;
  frame: Float32Array;
  hasHand: boolean;
};

export type WordCaptureOptions = {
  pauseLengthMs?: number;
  motionThreshold?: number;
  minFrames?: number;
};

export type WordCaptureStepResult = {
  state: WordCaptureState;
  /** Raw frames for one completed sign when its capture just ended. */
  completed: readonly Float32Array[] | null;
  capturing: boolean;
};

export function createWordCaptureState(): WordCaptureState {
  return {
    phase: 'idle',
    frames: [],
    previous: null,
    lastMotionAtMs: 0,
  };
}

/**
 * Mean Euclidean movement of the hand landmarks (points 0..41) between two
 * raw 98-value frames, using only points visible in both frames.
 */
export function meanHandMotion(
  previous: ArrayLike<number>,
  current: ArrayLike<number>,
): number {
  const limit = 42 * 2;
  let total = 0;
  let count = 0;
  for (let i = 0; i < limit; i += 2) {
    const px = previous[i];
    const py = previous[i + 1];
    const cx = current[i];
    const cy = current[i + 1];
    if (
      px === undefined ||
      py === undefined ||
      cx === undefined ||
      cy === undefined ||
      !Number.isFinite(px) ||
      !Number.isFinite(py) ||
      !Number.isFinite(cx) ||
      !Number.isFinite(cy)
    ) {
      continue;
    }
    total += Math.hypot(cx - px, cy - py);
    count++;
  }
  return count === 0 ? 0 : total / count;
}

/** Drop the still pause at the end, which the training clips did not have. */
function trimPause(frames: readonly Float32Array[], movedCount: number): readonly Float32Array[] {
  if (movedCount === 0) return frames;
  return frames.slice(0, Math.max(WORD_MIN_CAPTURE_FRAMES, movedCount + WORD_TAIL_FRAMES));
}

function validateOptions(options: WordCaptureOptions): {
  pauseLengthMs: number;
  motionThreshold: number;
  minFrames: number;
} {
  const pauseLengthMs = options.pauseLengthMs ?? WORD_PAUSE_LENGTH_MS;
  const motionThreshold = options.motionThreshold ?? WORD_STILLNESS_MOTION;
  const minFrames = options.minFrames ?? WORD_MIN_CAPTURE_FRAMES;
  if (!Number.isFinite(pauseLengthMs) || pauseLengthMs <= 0) {
    throw new RangeError('pauseLengthMs must be a positive finite number');
  }
  if (!Number.isFinite(motionThreshold) || motionThreshold < 0) {
    throw new RangeError('motionThreshold must be a non-negative finite number');
  }
  if (!Number.isInteger(minFrames) || minFrames < 1) {
    throw new RangeError('minFrames must be a positive integer');
  }
  return { pauseLengthMs, motionThreshold, minFrames };
}

/**
 * Advance the hands-free capture state machine by one tracked video frame.
 * The state is pure: neither the previous state nor its frames are mutated.
 */
export function stepWordCapture(
  state: WordCaptureState,
  input: WordCaptureFrameInput,
  options: WordCaptureOptions = {},
): WordCaptureStepResult {
  const { pauseLengthMs, motionThreshold, minFrames } = validateOptions(options);
  const { nowMs, frame, hasHand } = input;
  if (!Number.isFinite(nowMs)) {
    throw new RangeError('nowMs must be a finite number');
  }
  if (frame.length !== WORD_FRAME_LENGTH && frame.length !== SIGN_FRAME_LENGTH) {
    throw new Error(
      `word frame must have ${WORD_FRAME_LENGTH} values; received ${frame.length}`,
    );
  }

  if (!hasHand) {
    if (state.phase === 'capturing') {
      const lostAtMs = state.lostAtMs ?? nowMs;
      if (nowMs - lostAtMs < WORD_LOST_GRACE_MS) {
        return { state: { ...state, lostAtMs }, completed: null, capturing: true };
      }
    }
    if (state.phase === 'capturing' && state.frames.length >= minFrames) {
      return {
        state: createWordCaptureState(),
        completed: trimPause(state.frames, state.movedCount ?? 0),
        capturing: false,
      };
    }
    if (state.phase === 'idle' && state.frames.length === 0 && state.previous === null) {
      return { state, completed: null, capturing: false };
    }
    return {
      state: createWordCaptureState(),
      completed: null,
      capturing: false,
    };
  }

  const snapshot = Float32Array.from(frame);

  if (state.phase === 'idle') {
    return {
      state: {
        phase: 'capturing',
        frames: [snapshot],
        previous: snapshot,
        lastMotionAtMs: nowMs,
        startedAtMs: nowMs,
      },
      completed: null,
      capturing: true,
    };
  }

  if (state.phase === 'waiting') {
    const motion =
      state.previous === null ? Infinity : meanHandMotion(state.previous, snapshot);
    if (motion > motionThreshold) {
      return {
        state: {
          phase: 'capturing',
          frames: [snapshot],
          previous: snapshot,
          lastMotionAtMs: nowMs,
          startedAtMs: nowMs,
        },
        completed: null,
        capturing: true,
      };
    }
    return {
      state: { ...state, previous: snapshot },
      completed: null,
      capturing: false,
    };
  }

  const motion =
    state.previous === null ? 0 : meanHandMotion(state.previous, snapshot);
  const lastMotionAtMs = motion > motionThreshold ? nowMs : state.lastMotionAtMs;
  const frames = [...state.frames, snapshot];
  const movedCount = motion > motionThreshold ? frames.length : (state.movedCount ?? 0);

  const startedAtMs = state.startedAtMs ?? nowMs;
  if (nowMs - lastMotionAtMs >= pauseLengthMs || nowMs - startedAtMs >= WORD_MAX_CAPTURE_MS) {
    const completed = frames.length >= minFrames ? trimPause(frames, movedCount) : null;
    return {
      state: {
        phase: completed === null ? 'idle' : 'waiting',
        frames: [],
        previous: snapshot,
        lastMotionAtMs,
      },
      completed,
      capturing: false,
    };
  }

  return {
    state: {
      phase: 'capturing',
      frames,
      previous: snapshot,
      lastMotionAtMs,
      movedCount,
      startedAtMs,
    },
    completed: null,
    capturing: true,
  };
}
