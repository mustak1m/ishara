import { describe, expect, it } from 'vitest';
import {
  createLetterMotionGate,
  meanLandmarkMotion,
  MOTION_ENTER,
} from '../src/recognition/letterMotion';
import type { Landmark } from '../src/recognition/types';

function hand(dx = 0, dy = 0, jitter = 0): Landmark[] {
  const points = Array.from({ length: 21 }, (_, i) => ({
    x: 0.4 + dx + jitter * Math.sin(i * 2.1),
    y: 0.6 + dy + jitter * Math.cos(i * 1.7),
    z: 0,
  }));
  points[9]!.y -= 0.1;
  return points;
}

describe('letter motion gate', () => {
  it('measures whole-hand and finger movement relative to hand size', () => {
    const previous = hand();
    expect(meanLandmarkMotion(null, previous, 1)).toBe(0);
    expect(meanLandmarkMotion(previous, hand(), 1)).toBe(0);
    expect(meanLandmarkMotion(previous, hand(0.05, 0), 1)).toBeGreaterThan(0);
    expect(meanLandmarkMotion(previous, hand(0.05, 0), 4 / 3)).toBeGreaterThan(
      meanLandmarkMotion(previous, hand(0.05, 0), 1),
    );
  });

  it('stays still under tracking jitter and turns moving when the hand travels', () => {
    const gate = createLetterMotionGate();
    let now = 0;
    let step = gate.step({ landmarks: hand(), aspect: 1 });
    for (let i = 0; i < 20; i++) {
      now += 33;
      step = gate.step({
        landmarks: hand(0, 0, 0.002),
        aspect: 1,
      });
    }
    expect(step.moving).toBe(false);

    let moving = false;
    for (let i = 0; i < 5; i++) {
      now += 33;
      const result = gate.step({
        landmarks: hand(i * 0.03, 0),
        aspect: 1,
      });
      moving = result.moving;
    }
    expect(moving).toBe(true);
  });

  it('ignores a one-frame tracking spike while a letter is held', () => {
    const gate = createLetterMotionGate();
    let step = gate.step({ landmarks: hand(), aspect: 1 });
    step = gate.step({ landmarks: hand(0.02, 0), aspect: 1 });
    expect(step.moving).toBe(false);
    step = gate.step({ landmarks: hand(), aspect: 1 });
    expect(step.moving).toBe(false);
  });

  it('ignores webcam depth jitter while the hand is still', () => {
    const gate = createLetterMotionGate();
    let now = 0;
    let step = gate.step({ landmarks: hand(), aspect: 1 });
    for (let i = 0; i < 20; i++) {
      now += 33;
      const jittered = hand();
      for (const point of jittered) point.z = 0.02 * Math.sin(i * 2.3 + point.x * 40);
      step = gate.step({ landmarks: jittered, aspect: 1 });
    }
    expect(step.moving).toBe(false);
  });

  it('resets when the hand disappears and lets a new still hand settle', () => {
    const gate = createLetterMotionGate();
    gate.step({ landmarks: hand(), aspect: 1 });
    let step = gate.step({ landmarks: hand(0.05, 0), aspect: 1 });
    expect(step.moving).toBe(true);
    gate.step({ landmarks: null, aspect: 1 });
    step = gate.step({ landmarks: hand(0.1, 0), aspect: 1 });
    expect(step.moving).toBe(false);
    expect(step.motion).toBe(0);
    expect(MOTION_ENTER).toBeGreaterThan(0);
  });
});
