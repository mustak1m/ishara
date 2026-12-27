import type { Landmark } from './types';

/** Euclidean distance between two landmarks, scaled by the video aspect. */
export function landmarkDistance(a: Landmark, b: Landmark, aspect: number): number {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y, (a.z - b.z) * aspect);
}

/**
 * Straightness works whichever way the finger points, including at the camera.
 * Returns knuckle-to-tip distance divided by the three bone lengths.
 */
export function fingerStraightness(
  hand: readonly Landmark[],
  tip: number,
  aspect: number,
): number {
  const bone = (i: number) => landmarkDistance(hand[i]!, hand[i + 1]!, aspect);
  const length = bone(tip - 3) + bone(tip - 2) + bone(tip - 1);
  return length > 0 ? landmarkDistance(hand[tip - 3]!, hand[tip]!, aspect) / length : 0;
}

/** Wrist to middle-knuckle length, used as the hand-size unit. */
export function palmSize(hand: readonly Landmark[], aspect: number): number {
  return landmarkDistance(hand[0]!, hand[9]!, aspect);
}

/** Thumb tip far from the pinky knuckle, as in Y, L, G or an open hand. */
export function isThumbOut(
  hand: readonly Landmark[],
  aspect: number,
  threshold = 1.45,
): boolean {
  const palm = palmSize(hand, aspect);
  return palm > 0 && landmarkDistance(hand[4]!, hand[17]!, aspect) > palm * threshold;
}

const OPEN_FINGER_STRAIGHT = 0.78;
const OPEN_SPREAD_SPAN = 1.25;

/**
 * An open, spread hand is not one of the 24 static letters. All four fingers
 * must be straight and either spread wide apart or the thumb clearly out of
 * the palm. B keeps its fingers together and thumb tucked; W/C/V/F/K do not
 * straighten all four fingers, so real letters pass.
 */
export function isOpenSpreadHand(hand: readonly Landmark[], aspect: number): boolean {
  if (hand.length < 21) return false;
  const palm = palmSize(hand, aspect);
  if (!(palm > 1e-6) || !Number.isFinite(palm)) return false;

  const fingers = [8, 12, 16, 20];
  for (const tip of fingers) {
    if (!(fingerStraightness(hand, tip, aspect) > OPEN_FINGER_STRAIGHT)) return false;
  }

  const thumbOut = isThumbOut(hand, aspect);
  const spread =
    landmarkDistance(hand[8]!, hand[20]!, aspect) > palm * OPEN_SPREAD_SPAN;
  return thumbOut || spread;
}
