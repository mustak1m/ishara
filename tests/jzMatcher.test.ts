import { describe, expect, it } from 'vitest';
import { createJZCapturer, jzHandshape, matchesStroke, type Path } from '../src/recognition/jzMatcher';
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
    points[tip - 2]!.y -= 0.14;
    points[tip]!.y -= extended.includes(tip) ? 0.22 : 0.08;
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
    expect(jzHandshape(hand([8]), 1)).toBe('Z');
    expect(jzHandshape(hand([8, 12]), 1)).toBeNull();
  });

  it('matches both strokes in either mirroring', () => {
    for (const path of [J, mirror(J)]) expect(matchesStroke(path, 'J')).toBe(true);
    for (const path of [Z, mirror(Z)]) expect(matchesStroke(path, 'Z')).toBe(true);
  });

  it('rejects other movements', () => {
    const others = [
      trace([[0, 0], [1, 0]]),
      trace([[0, 0], [0, 1]]),
      trace([[0, 0], [0, 1], [0.7, 1]]),
      trace([[0, 0], [1, 0], [0.3, 1]]),
      trace([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
      trace([[0, 0], [1, 0], [0, 0], [1, 0]]),
    ];
    for (const path of others) {
      expect(matchesStroke(path, 'J')).toBe(false);
      expect(matchesStroke(path, 'Z')).toBe(false);
    }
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

  it('ignores a still hand and tiny movements', () => {
    expect(perform(8, Z, 0)).toEqual([]);
    expect(perform(8, Z, 0.03)).toEqual([]);
  });
});
