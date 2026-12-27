import { describe, expect, it } from 'vitest';
import {
  fingerStraightness,
  isOpenSpreadHand,
  isThumbOut,
  landmarkDistance,
  palmSize,
} from '../src/recognition/handShape';
import type { Landmark } from '../src/recognition/types';

type P = [x: number, y: number, z?: number];

function makeHand(points: Record<number, P>): Landmark[] {
  const hand: Landmark[] = Array.from({ length: 21 }, () => ({ x: 0.4, y: 0.55, z: 0 }));
  hand[0] = { x: 0.4, y: 0.65, z: 0 };
  hand[9] = { x: 0.4, y: 0.55, z: 0 };
  for (const [index, [x, y, z = 0]] of Object.entries(points)) {
    hand[Number(index)] = { x, y, z };
  }
  return hand;
}

/** Four straight fingers, spread apart with the thumb out (not a letter). */
function openHand(): Landmark[] {
  return makeHand({
    1: [0.37, 0.61], 2: [0.34, 0.58], 3: [0.31, 0.55], 4: [0.27, 0.51],
    5: [0.37, 0.56], 6: [0.365, 0.51], 7: [0.36, 0.46], 8: [0.355, 0.41],
    10: [0.4, 0.49], 11: [0.4, 0.43], 12: [0.4, 0.37],
    13: [0.43, 0.56], 14: [0.435, 0.51], 15: [0.44, 0.46], 16: [0.445, 0.41],
    17: [0.46, 0.57], 18: [0.47, 0.53], 19: [0.48, 0.49], 20: [0.49, 0.45],
  });
}

/** B: four straight fingers held together, thumb tucked in. */
function bHand(): Landmark[] {
  return makeHand({
    1: [0.39, 0.62], 2: [0.4, 0.6], 3: [0.41, 0.59], 4: [0.42, 0.58],
    5: [0.385, 0.56], 6: [0.385, 0.52], 7: [0.385, 0.48], 8: [0.385, 0.44],
    10: [0.4, 0.5], 11: [0.4, 0.45], 12: [0.4, 0.4],
    13: [0.415, 0.56], 14: [0.415, 0.52], 15: [0.415, 0.48], 16: [0.415, 0.44],
    17: [0.43, 0.57], 18: [0.43, 0.55], 19: [0.43, 0.53], 20: [0.43, 0.51],
  });
}

function wHand(): Landmark[] {
  const hand = openHand();
  // Pinky curled in; index, middle and ring only.
  hand[17] = { x: 0.46, y: 0.57, z: 0 };
  hand[18] = { x: 0.465, y: 0.55, z: 0 };
  hand[19] = { x: 0.46, y: 0.53, z: 0 };
  hand[20] = { x: 0.455, y: 0.55, z: 0 };
  return hand;
}

function cHand(): Landmark[] {
  const hand = openHand();
  // Fingers curved inward, not straight.
  hand[8] = { x: 0.37, y: 0.54, z: 0 };
  hand[12] = { x: 0.4, y: 0.53, z: 0 };
  hand[16] = { x: 0.43, y: 0.54, z: 0 };
  hand[20] = { x: 0.46, y: 0.55, z: 0 };
  return hand;
}

describe('hand shape geometry', () => {
  it('measures landmark distance with the aspect ratio', () => {
    const a = { x: 0, y: 0, z: 0 };
    const b = { x: 0.1, y: 0, z: 0 };
    expect(landmarkDistance(a, b, 1)).toBeCloseTo(0.1);
    expect(landmarkDistance(a, b, 2)).toBeCloseTo(0.2);
  });

  it('computes palm size, finger straightness and thumb-out', () => {
    const hand = openHand();
    expect(palmSize(hand, 1)).toBeCloseTo(0.1);
    expect(fingerStraightness(hand, 8, 1)).toBeGreaterThan(0.9);
    expect(isThumbOut(hand, 1)).toBe(true);
    expect(isThumbOut(bHand(), 1)).toBe(false);
  });

  it('rejects an open spread hand but passes B, W and C', () => {
    expect(isOpenSpreadHand(openHand(), 1)).toBe(true);
    expect(isOpenSpreadHand(bHand(), 1)).toBe(false);
    expect(isOpenSpreadHand(wHand(), 1)).toBe(false);
    expect(isOpenSpreadHand(cHand(), 1)).toBe(false);
  });
});
