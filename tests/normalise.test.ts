import { describe, expect, it } from 'vitest';
import { normalise } from '../src/recognition/normalise';
import { FEATURE_COUNT, HAND_POINT_COUNT, type Landmark } from '../src/recognition/types';

/** 21 landmarks stacked on the wrist (zero hand size). */
const wristOnly = (): Landmark[] =>
  Array.from({ length: HAND_POINT_COUNT }, () => ({ x: 0.4, y: 0.5, z: 0.1 }));

describe('normalise', () => {
  it('returns 63 features with the wrist at the origin and the farthest point at distance 1', () => {
    const hand = wristOnly();
    hand[1] = { x: 0.5, y: 0.5, z: 0.1 }; // dx = 0.1 * 4/3, dy = 0
    hand[5] = { x: 0.4, y: 0.7, z: 0.1 }; // dy = 0.2 (largest)

    const features = normalise(hand, 4 / 3);
    expect(features).not.toBeNull();
    if (features === null) return;

    expect(features).toHaveLength(FEATURE_COUNT);
    expect(Array.from(features.slice(0, 3))).toEqual([0, 0, 0]);
    expect(Array.from(features).every(Number.isFinite)).toBe(true);

    // point 1: 0.13333 / 0.2
    expect(features[3]).toBeCloseTo(2 / 3, 6);
    expect(features[4]).toBeCloseTo(0, 6);
    expect(features[5]).toBeCloseTo(0, 6);
    // point 5: dy 0.2 / 0.2
    expect(features[15]).toBeCloseTo(0, 6);
    expect(features[16]).toBeCloseTo(1, 6);
    expect(features[17]).toBeCloseTo(0, 6);
  });

  it('scales x and z by aspect and leaves y unchanged', () => {
    const hand = wristOnly(); // wrist at (0.4, 0.5, 0.1)
    hand[1] = { x: 0.6, y: 0.5, z: 0.1 }; // dx = 0.2 * aspect
    hand[2] = { x: 0.4, y: 0.5, z: 0.3 }; // dz = 0.2 * aspect
    hand[3] = { x: 0.4, y: 0.3, z: 0.1 }; // dy = -0.2

    const features = normalise(hand, 2);
    expect(features).not.toBeNull();
    if (features === null) return;

    // Scaled deltas: (0.4, 0, 0), (0, 0, 0.4), (0, -0.2, 0); largest distance 0.4.
    expect(features[3]).toBeCloseTo(1, 6);
    expect(features[4]).toBeCloseTo(0, 6);
    expect(features[5]).toBeCloseTo(0, 6);

    expect(features[6]).toBeCloseTo(0, 6);
    expect(features[7]).toBeCloseTo(0, 6);
    expect(features[8]).toBeCloseTo(1, 6);

    expect(features[9]).toBeCloseTo(0, 6);
    expect(features[10]).toBeCloseTo(-0.5, 6);
    expect(features[11]).toBeCloseTo(0, 6);
  });

  it('is translation invariant and does not mirror landmarks', () => {
    const hand = wristOnly();
    hand[4] = { x: -0.6, y: 0.5, z: 0.1 }; // left of the wrist

    const original = normalise(hand, 4 / 3);
    const shifted = hand.map((point) => ({
      x: point.x + 0.2,
      y: point.y - 0.3,
      z: point.z + 0.5,
    }));
    const moved = normalise(shifted, 4 / 3);

    expect(original).not.toBeNull();
    expect(moved).not.toBeNull();
    if (original === null || moved === null) return;

    expect(moved[12]).toBeLessThan(0);
    for (let i = 0; i < FEATURE_COUNT; i++) {
      expect(moved[i]).toBeCloseTo(original[i] ?? Number.NaN, 5);
    }
  });

  it('returns null when there is no usable hand', () => {
    const hand = wristOnly();

    expect(normalise([], 4 / 3)).toBeNull();
    expect(normalise(hand.slice(0, 20), 4 / 3)).toBeNull();
    expect(normalise([...hand, { x: 1, y: 1, z: 1 }], 4 / 3)).toBeNull();

    expect(normalise(hand, 0)).toBeNull();
    expect(normalise(hand, -1)).toBeNull();
    expect(normalise(hand, Number.NaN)).toBeNull();
    expect(normalise(hand, Number.POSITIVE_INFINITY)).toBeNull();

    // Every point equals the wrist, so hand size is zero.
    expect(normalise(wristOnly(), 4 / 3)).toBeNull();

    const nanPoint = hand.map((point, index) =>
      index === 7 ? { ...point, x: Number.NaN } : point,
    );
    expect(normalise(nanPoint, 4 / 3)).toBeNull();

    const infinitePoint = hand.map((point, index) =>
      index === 7 ? { ...point, z: Number.POSITIVE_INFINITY } : point,
    );
    expect(normalise(infinitePoint, 4 / 3)).toBeNull();
  });
});
