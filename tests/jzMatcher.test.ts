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

  it('rejects open, spread, extended fingers and Y', () => {
    expect(jzHandshape(hand([8, 12, 16, 20]), 1)).toBeNull();
    const y = hand([20]);
    y[4] = { x: y[17]!.x - 0.18, y: y[17]!.y, z: 0 };
    expect(jzHandshape(y, 1)).toBeNull();
    const l = hand([8]);
    l[4] = { x: l[17]!.x - 0.18, y: l[17]!.y, z: 0 };
    // L has index + thumb, but Z tolerates a resting thumb.
    expect(jzHandshape(l, 1)).toBe('Z');
    const extendedMiddle = hand([8]);
    extendedMiddle[10]!.y = 0.4;
    extendedMiddle[11]!.y = 0.3;
    extendedMiddle[12]!.y = 0.2;
    expect(jzHandshape(extendedMiddle, 1)).toBeNull();
    // A partly folded pinky is still a Z base, not a clearly extended finger.
    const partlyFoldedPinky = hand([8]);
    partlyFoldedPinky[20]!.y = 0.426;
    expect(jzHandshape(partlyFoldedPinky, 1)).toBe('Z');
    const loosePinky = hand([8]);
    loosePinky[20]!.y = 0.318;
    expect(jzHandshape(loosePinky, 1)).toBe('Z');
  });

  it('matches both strokes in either mirroring, after extra movement', () => {
    for (const path of [J, mirror(J)]) expect(isJStroke(path, 0.5)).toBe(true);
    const approach = trace([[0, 1.5], [0, 0]]);
    for (const path of [Z, mirror(Z), [...approach, ...Z]]) expect(isZStroke(path, 0.5)).toBe(true);
    // A tilted or smaller Z still traces the same three alternating legs.
    const tilted = trace([[0, 0], [0.9, 0.8], [0.1, 1.7], [1, 2.5]]);
    expect(isZStroke(tilted, 0.5)).toBe(true);
    const small = trace([[0, 0], [0.8, 0.02], [0.15, 0.55], [0.85, 0.6]]);
    expect(isZStroke(small, 0.2)).toBe(true);
  });

  it('rejects other movements', () => {
    const others = [
      trace([[0, 0], [1, 0]]),
      trace([[0, 0], [0, 1]]),
      trace([[0, 0], [1, 0], [0, 0], [1, 0]]),
      trace([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
    ];
    for (const path of others) expect(isZStroke(path, 0.5)).toBe(false);
    // A straight swipe back and forth is not a Z even when the hand is tilted.
    const swipe = trace([[0, 0], [1, 0], [0, 0], [1, 0]]);
    for (const degrees of [15, 30, 45]) {
      const radians = (degrees * Math.PI) / 180;
      const cos = Math.cos(radians);
      const sin = Math.sin(radians);
      const tilted = swipe.map(([x, y]) => [x * cos - y * sin, x * sin + y * cos] as [number, number]);
      expect(isZStroke(tilted, 0.5)).toBe(false);
    }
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
    expect(perform(8, Z, 0.12)).toEqual(['Z']);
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

  it('still detects a stroke after the Z/J shape was held still', () => {
    // Holding the base shape (D or I) first must not lock out the moving
    // letter; the moving letter is appended after any static letter.
    const capturer = createJZCapturer();
    const letters: string[] = [];
    const frames: Path = [...Array(45).fill(Z[0]), ...Z, ...Array(25).fill(Z[Z.length - 1])];
    frames.forEach(([x, y], i) => {
      const landmarks = hand([8], (x - Z[0]![0]) * 0.2, (y - Z[0]![1]) * 0.2);
      const { letter } = capturer.step({ nowMs: i * 33, landmarks, aspect: 1 });
      if (letter !== null) letters.push(letter);
    });
    expect(letters).toEqual(['Z']);
  });

  it('releases the latched shape quickly so the next letter is not blocked', () => {
    const capturer = createJZCapturer();
    const letters: string[] = [];
    const frames: Path = [...Array(15).fill(Z[0]), ...Z, ...Array(25).fill(Z[Z.length - 1])];
    let last = { letter: null as string | null, busy: false, following: true };
    frames.forEach(([x, y], i) => {
      const landmarks = hand([8], (x - Z[0]![0]) * 0.2, (y - Z[0]![1]) * 0.2);
      last = capturer.step({ nowMs: i * 33, landmarks, aspect: 1 });
      if (last.letter !== null) letters.push(last.letter);
    });
    expect(letters).toEqual(['Z']);
    expect(last.busy).toBe(true);
    const endMs = frames.length * 33;
    // Drop the handshape: after GAP_MS it releases without waiting 1.2 s.
    const released = capturer.step({ nowMs: endMs + 400, landmarks: null, aspect: 1 });
    expect(released.following).toBe(false);
    expect(released.busy).toBe(false);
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

  it('detects a tilted, jittery or briefly flickering Z', () => {
    const rotate = (path: Path, degrees: number): Path => {
      const radians = (degrees * Math.PI) / 180;
      const cos = Math.cos(radians);
      const sin = Math.sin(radians);
      return path.map(([x, y]) => [x * cos - y * sin, x * sin + y * cos]);
    };
    const detect = (path: Path, noise: number, flicker: boolean): string[] => {
      const capturer = createJZCapturer();
      const start = path[0]!;
      const last = path[path.length - 1]!;
      const frames: Path = [...Array(15).fill(start), ...path, ...Array(25).fill(last)];
      const letters: string[] = [];
      frames.forEach(([x, y], i) => {
        const nx = noise * Math.sin(i * 2.3);
        const ny = noise * Math.cos(i * 1.7);
        const fingers = flicker && i % 7 === 3 ? [8, 20] : [8];
        const landmarks = hand(
          fingers,
          (x - start[0] + nx) * 0.1,
          (y - start[1] + ny) * 0.1,
        );
        const result = capturer.step({ nowMs: i * 33, landmarks, aspect: 4 / 3 });
        if (result.letter !== null) letters.push(result.letter);
      });
      return letters;
    };
    expect(detect(rotate(Z, 45), 0, false)).toEqual(['Z']);
    expect(detect(rotate(Z, 90), 0, false)).toEqual(['Z']);
    expect(detect(Z, 0.08, false)).toEqual(['Z']);
    expect(detect(Z, 0, true)).toEqual(['Z']);
  });

  it('reports tracing only while a J/Z-shaped fingertip moves', () => {
    const capturer = createJZCapturer();
    let result = capturer.step({ nowMs: 0, landmarks: hand([8]), aspect: 1 });
    expect(result.following).toBe(true);
    expect(result.tracing).toBe(false);
    result = capturer.step({ nowMs: 33, landmarks: hand([8], 0.03, 0), aspect: 1 });
    expect(result.tracing).toBe(true);
    result = capturer.step({ nowMs: 500, landmarks: hand([8], 0.03, 0), aspect: 1 });
    expect(result.following).toBe(true);
    expect(result.tracing).toBe(false);
  });

  it('does not turn a brief J/Z-shaped transition into a letter', () => {
    const capturer = createJZCapturer();
    const letters: string[] = [];
    const start = J[0]!;
    const frames: Path = [...J, ...Array(25).fill(J[J.length - 1])];
    frames.forEach(([x, y], i) => {
      // Only the first two frames look like a pinky; the rest is another hand.
      const fingers = i < 2 ? [20] : [8, 12, 16, 20];
      const landmarks = hand(fingers, (x - start[0]) * 0.2, (y - start[1]) * 0.2);
      const result = capturer.step({ nowMs: i * 33, landmarks, aspect: 1 });
      if (result.letter !== null) letters.push(result.letter);
    });
    expect(letters).toEqual([]);
  });

  it('ignores a still hand and tiny movements', () => {
    expect(perform(8, Z, 0)).toEqual([]);
    expect(perform(8, Z, 0.03)).toEqual([]);
  });
});
