import type { Landmark } from './types';

/** Normalised per-frame movement that starts/stops treating a hand as moving. */
export const MOTION_ENTER = 0.12;
export const MOTION_EXIT = 0.06;
// Smoothing damps one-off landmark spikes so they do not reset a held letter.
const SMOOTHING = 0.3;

function handSize(landmarks: readonly Landmark[], aspect: number): number {
  const wrist = landmarks[0];
  const middleKnuckle = landmarks[9];
  if (wrist === undefined || middleKnuckle === undefined) return 0;
  // 2D hand size: depth (z) from a single webcam is noisy and should not count
  // as movement while a letter is held still.
  return Math.hypot(
    (wrist.x - middleKnuckle.x) * aspect,
    wrist.y - middleKnuckle.y,
  );
}

/**
 * Mean movement of all 21 hand landmarks between two frames, as a fraction of
 * the hand size (wrist to middle knuckle). Whole-hand motion and finger-shape
 * changes both count; tracking jitter stays small. Depth is ignored because
 * webcam z jitter would otherwise reset a letter held still.
 */
export function meanLandmarkMotion(
  previous: readonly Landmark[] | null,
  current: readonly Landmark[],
  aspect: number,
): number {
  if (previous === null || previous.length !== current.length || current.length === 0) {
    return 0;
  }
  if (!Number.isFinite(aspect) || aspect <= 0) return 0;
  const size = handSize(current, aspect);
  if (!(size > 1e-6) || !Number.isFinite(size)) return 0;

  let total = 0;
  for (let i = 0; i < current.length; i++) {
    const a = previous[i];
    const b = current[i];
    if (a === undefined || b === undefined) continue;
    total += Math.hypot((b.x - a.x) * aspect, b.y - a.y);
  }
  return total / current.length / size;
}

export type LetterMotionInput = {
  landmarks: readonly Landmark[] | null;
  aspect: number;
};

export type LetterMotionResult = {
  /** True while the hand is moving enough that a static letter must not lock. */
  moving: boolean;
  /** Smoothed movement ratio, useful for tests/debug. */
  motion: number;
};

/**
 * Pure motion gate for the static letter decoder. A single noisy frame cannot
 * flip the state because the ratio is smoothed and uses hysteresis. It keeps
 * no browser or React references so it can be unit tested in plain Node.
 */
export function createLetterMotionGate() {
  let previous: readonly Landmark[] | null = null;
  let smoothed = 0;
  let moving = false;

  const reset = () => {
    previous = null;
    smoothed = 0;
    moving = false;
  };

  const step = ({ landmarks, aspect }: LetterMotionInput): LetterMotionResult => {
    if (landmarks === null) {
      reset();
      return { moving: false, motion: 0 };
    }
    const raw = meanLandmarkMotion(previous, landmarks, aspect);
    previous = landmarks;
    if (!Number.isFinite(raw)) return { moving, motion: smoothed };
    smoothed = smoothed * (1 - SMOOTHING) + raw * SMOOTHING;
    moving = moving ? smoothed > MOTION_EXIT : smoothed > MOTION_ENTER;
    return { moving, motion: smoothed };
  };

  return { step, reset };
}
