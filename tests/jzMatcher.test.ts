import { describe, expect, it } from 'vitest';
import { createJZCapturer, isJStroke, isZStroke, jzHandshape, type Path } from '../src/recognition/jzMatcher';
import type { Landmark } from '../src/recognition/types';

/** Straight segments between corners, with a little jitter. */
function trace(corners: Path, steps = 10): Path {
  const path: Path = [];
  for (let i = 1; i < corners.length; i++) {
    const [ax, ay] = corners[i - 1]!;
    const [bx, by] = corners[i]!;
    for (let k = 0; k < steps; k++) {
      const jitter = 0.01 * Math.sin(path.length * 7);
      path.push([ax + ((bx - ax) * k) / steps + jitter, ay + ((by - ay) * k) / steps - jitter]);
    }
  }
  return path;
}

const Z = trace([[0, 0], [0.9, 0.05], [0.1, 0.9], [1, 0.95]]);
const J = trace([[0.6, 0], [0.62, 0.6], [0.5, 0.92], [0.3, 1], [0.08, 0.85], [0, 0.65]]);
const mirror = (path: Path): Path => path.map(([x, y]) => [-x, y]);

/** Upright hand with the chosen fingers extended, moved by (dx, dy). */
function hand(extended: number[], dx = 0, dy = 0): Landmark[] {
  const points = Array.from({ length: 21 }, () => ({ x: 0.4 + dx, y: 0.6 + dy, z: 0 }));
  points[9]!.y -= 0.1;
  for (const tip of [8, 12, 16, 20]) {
    const open = extended.includes(tip);
    // knuckle, two joints, tip: straight up, or curled back down
    const heights = open ? [0.1, 0.14, 0.18, 0.22] : [0.1, 0.14, 0.12, 0.09];
    heights.forEach((h, i) => (points[tip - 3 + i]!.y = 0.6 + dy - h));
  }
  return points;
}

/** Hold, trace the path, then rest. Returns every letter emitted. */
function perform(tip: number, path: Path, scale = 0.2): string[] {
  const capturer = createJZCapturer();
  const start = path[0]!;
  const last = path[path.length - 1]!;
  const frames: Path = [...Array(15).fill(start), ...path, ...Array(25).fill(last)];
  const letters: string[] = [];
  frames.forEach(([x, y], i) => {
    const landmarks = hand([tip], (x - start[0]) * scale, (y - start[1]) * scale);
    const result = capturer.step({ nowMs: i * 33, landmarks, aspect: 1 });
    if (result.letter !== null) letters.push(result.letter);
  });
  return letters;
}

describe('J/Z', () => {
  it('reads the handshape', () => {
    expect(jzHandshape(hand([20]), 1)).toBe('J');
    const y = hand([20]);
    y[4] = { x: y[17]!.x - 0.18, y: y[17]!.y, z: 0 };
    expect(jzHandshape(y, 1)).toBeNull();
    expect(jzHandshape(hand([8]), 1)).toBe('Z');
    expect(jzHandshape(hand([8, 12]), 1)).toBeNull();
  });

  it('rejects open, spread, half-extended hands and Y', () => {
    expect(jzHandshape(hand([8, 12, 16, 20]), 1)).toBeNull();
    const y = hand([20]);
    y[4] = { x: y[17]!.x - 0.18, y: y[17]!.y, z: 0 };
    expect(jzHandshape(y, 1)).toBeNull();
    const l = hand([8]);
    l[4] = { x: l[17]!.x - 0.18, y: l[17]!.y, z: 0 };
    // L has index + thumb, but Z tolerates a resting thumb.
    expect(jzHandshape(l, 1)).toBe('Z');
    const halfExtendedMiddle = hand([8]);
    halfExtendedMiddle[12]!.y = 0.25;
    expect(jzHandshape(halfExtendedMiddle, 1)).toBeNull();
    // A partly folded pinky is still a Z base, not a fully extended finger.
    const partlyFoldedPinky = hand([8]);
    partlyFoldedPinky[20]!.y = 0.3;
    expect(jzHandshape(partlyFoldedPinky, 1)).toBe('Z');
  });

  it('matches both strokes in either mirroring, after extra movement', () => {
    for (const path of [J, mirror(J)]) expect(isJStroke(path, 0.5)).toBe(true);
    const approach = trace([[0, 1.5], [0, 0]]);
    for (const path of [Z, mirror(Z), [...approach, ...Z]]) expect(isZStroke(path, 0.5)).toBe(true);
  });

  it('rejects other movements', () => {
    const others = [
      trace([[0, 0], [1, 0]]),
      trace([[0, 0], [0, 1]]),
      trace([[0, 0], [1, 0], [0, 0], [1, 0]]),
      trace([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
    ];
    for (const path of others) expect(isZStroke(path, 0.5)).toBe(false);
    for (const path of others.slice(0, 1)) expect(isJStroke(path, 0.5)).toBe(false);
    // Down and back up in place is not a J: it needs the sideways hook.
    expect(isJStroke(trace([[0, 0], [0, 1], [0, 0]]), 0.5)).toBe(false);
    // A plain diagonal V is not a J.
    expect(isJStroke(trace([[0, 0], [1, 1], [2, 0]]), 0.5)).toBe(false);
  });

  it('keeps a Z that pauses at the corners', () => {
    const corner = (i: number): Path => Array(20).fill(Z[i]);
    const paused = [...Z.slice(0, 10), ...corner(10), ...Z.slice(10, 20), ...corner(20), ...Z.slice(20)];
    expect(perform(8, paused)).toEqual(['Z']);
  });

  it('emits each letter once from camera frames', () => {
    expect(perform(20, J)).toEqual(['J']);
    expect(perform(8, Z)).toEqual(['Z']);
  });

  it('accepts J when the handshape is lost during the twist', () => {
    const capturer = createJZCapturer();
    const letters: string[] = [];
    const frames: Path = [...Array(15).fill(J[0]), ...J, ...Array(30).fill(J[J.length - 1])];
    frames.forEach(([x, y], i) => {
      const fingers = i > 30 ? [] : [20];
      const landmarks = hand(fingers, (x - 0.6) * 0.2, y * 0.2);
      const { letter } = capturer.step({ nowMs: i * 33, landmarks, aspect: 1 });
      if (letter !== null) letters.push(letter);
    });
    expect(letters).toEqual(['J']);
  });

  it('never replaces a letter that is already typed', () => {
    const capturer = createJZCapturer();
    const letters: string[] = [];
    const frames: Path = [...Array(30).fill(J[0]), ...J, ...Array(25).fill(J[J.length - 1])];
    frames.forEach(([x, y], i) => {
      const landmarks = hand([20], (x - 0.6) * 0.2, y * 0.2);
      const { letter } = capturer.step({ nowMs: i * 33, landmarks, aspect: 1 });
      if (letter !== null) letters.push(letter);
      if (i === 27) capturer.commit(); // "I" typed
    });
    expect(letters).toEqual([]);
  });

  it('keeps checking a Z while the last leg arrives slowly', () => {
    const capturer = createJZCapturer();
    const letters: string[] = [];
    const fast = Z.slice(0, 25);
    const a = Z[24]!;
    const b = Z[29]!;
    const slow: Path = Array.from({ length: 60 }, (_, k) => {
      const t = (k + 1) / 60;
      return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    });
    const start = fast[0]!;
    const frames: Path = [...Array(15).fill(start), ...fast, ...slow, ...Array(25).fill(b)];
    frames.forEach(([x, y], i) => {
      const landmarks = hand([8], (x - start[0]) * 0.2, (y - start[1]) * 0.2);
      const result = capturer.step({ nowMs: i * 33, landmarks, aspect: 1 });
      if (result.letter !== null) letters.push(result.letter);
    });
    expect(letters).toEqual(['Z']);
  });

  it('ignores a still hand and tiny movements', () => {
    expect(perform(8, Z, 0)).toEqual([]);
    expect(perform(8, Z, 0.03)).toEqual([]);
  });
});
