/**
 * J and Z recogniser for Letters mode. Pure and rule based (not a trained model).
 *
 * While only the pinky (J) or only the index finger (Z) is extended, the
 * fingertip path of the last few seconds is kept. When the tip rests, or the
 * hand leaves, the path is checked:
 *   J: a downward movement with some sideways travel.
 *   Z: three sideways legs that alternate, the middle one going down.
 * Extra movement before the letter does not matter, and either mirroring works.
 */
import type { Landmark } from './types';

export type Point = [x: number, y: number];
export type Path = Point[];
export type JZLetter = 'J' | 'Z';

/** Tuning values. Distances are in hand sizes (wrist to middle knuckle). */
const STRAIGHT = 0.85; // knuckle-to-tip distance / finger length
const MOVE_DISTANCE = 0.2;
const MOVE_WINDOW_MS = 250;
const REST_MS = 350;
const BUSY_MS = 1200; // no static letters this long after movement
const HISTORY_MS = 5000;
const GAP_MS = 350; // tolerated handshape dropout while still
const MOVING_GAP_MS = 1200; // tolerated dropout in the middle of a stroke
const Y_THUMB = 1.35; // thumb tip to pinky knuckle, above this the thumb is out
const J_DROP = 0.6;
const J_SWEEP = 0.3;
const Z_LEG = 0.4;
const Z_FALL = 0.3;

const TIP: Record<JZLetter, number> = { J: 20, Z: 8 };

function distance(a: Landmark, b: Landmark, aspect: number): number {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y, (a.z - b.z) * aspect);
}

/** Which motion letter this handshape can start. */
export function jzHandshape(hand: readonly Landmark[], aspect: number): JZLetter | null {
  // Straightness works whichever way the finger points, including at the camera.
  const extended = (tip: number) => {
    const bone = (i: number) => distance(hand[i]!, hand[i + 1]!, aspect);
    const length = bone(tip - 3) + bone(tip - 2) + bone(tip - 1);
    return distance(hand[tip - 3]!, hand[tip]!, aspect) > length * STRAIGHT;
  };
  const [index, middle, ring, pinky] = [8, 12, 16, 20].map(extended);
  if (middle || ring) return null;
  // Y is a pinky with the thumb stuck out, which I and J do not have.
  const thumbOut =
    distance(hand[4]!, hand[17]!, aspect) > distance(hand[0]!, hand[9]!, aspect) * Y_THUMB;
  if (pinky && !index) return thumbOut ? null : 'J';
  if (index && !pinky) return 'Z';
  return null;
}

/** I and J share a handshape and only J moves, so the rule can be loose. */
export function isJStroke(path: Path, handSize: number): boolean {
  let top = Infinity;
  let drop = 0;
  for (const [, y] of path) {
    top = Math.min(top, y);
    drop = Math.max(drop, y - top);
  }
  const xs = path.map((p) => p[0]);
  return drop >= handSize * J_DROP && Math.max(...xs) - Math.min(...xs) >= handSize * J_SWEEP;
}

/** Looks for a zigzag from any starting point, so movement before the Z is ignored. */
export function isZStroke(path: Path, handSize: number): boolean {
  return path.some((_, start) => hasZigzag(path.slice(start), handSize));
}

/** Split the path where it turns back sideways, then look for a zigzag. */
function hasZigzag(path: Path, handSize: number): boolean {
  if (path.length < 4) return false;
  const leg = handSize * Z_LEG;
  const turns: Point[] = [path[0]!];
  let far = path[0]!;
  let direction = 0;
  for (const point of path) {
    const [x] = point;
    if (direction === 0) {
      if (Math.abs(x - turns[0]![0]) >= leg) {
        direction = Math.sign(x - turns[0]![0]);
        far = point;
      }
    } else if ((x - far[0]) * direction > 0) {
      far = point;
    } else if ((far[0] - x) * direction >= leg) {
      turns.push(far);
      far = point;
      direction = -direction;
    }
  }
  turns.push(far);

  const legs = turns.slice(1).map((end, i) => ({ dx: end[0] - turns[i]![0], dy: end[1] - turns[i]![1] }));
  return legs.some((middle, i) => {
    const first = legs[i - 1];
    const last = legs[i + 1];
    if (first === undefined || last === undefined) return false;
    const flat = (l: { dx: number; dy: number }) =>
      Math.abs(l.dx) >= leg && Math.abs(l.dy) < Math.abs(l.dx) * 0.75;
    return flat(first) && flat(last) && Math.abs(middle.dx) >= leg && middle.dy >= handSize * Z_FALL;
  });
}

export type JZInput = { nowMs: number; landmarks: readonly Landmark[] | null; aspect: number };

export type JZResult = {
  /** Letter recognised on this frame. */
  letter: JZLetter | null;
  /** True while tracing, and after a match until the handshape is released. */
  busy: boolean;
  /** True while a J or Z handshape is being followed. */
  following: boolean;
  /** Short status for the screen. */
  hint: string;
};

type Sample = { point: Point; ms: number };

export function createJZCapturer() {
  let shape: JZLetter | null = null;
  let history: Sample[] = [];
  let lastMove = -Infinity;
  let lastShape = 0;
  let handSize = 0;
  let latched = false;
  /** A static letter was typed with this handshape, so J/Z must not replace it. */
  let committed = false;

  const reset = () => {
    shape = null;
    history = [];
    lastMove = -Infinity;
    latched = false;
    committed = false;
  };

  const match = (): JZLetter | null => {
    if (shape === null || latched || committed || lastMove === -Infinity) return null;
    const path = history.map((s) => s.point);
    const found = shape === 'J' ? isJStroke(path, handSize) : isZStroke(path, handSize);
    return found ? shape : null;
  };

  const step = ({ nowMs, landmarks, aspect }: JZInput): JZResult => {
    const seen = landmarks === null ? null : jzHandshape(landmarks, aspect);
    const tolerated = nowMs - lastMove < BUSY_MS ? MOVING_GAP_MS : GAP_MS;

    if (shape !== null && seen !== shape && nowMs - lastShape > tolerated) {
      const letter = match();
      reset();
      return { letter, busy: false, following: false, hint: letter ? `${letter} detected` : 'no J/Z shape' };
    }
    if (shape === null) {
      if (seen === null) return { letter: null, busy: false, following: false, hint: 'no J/Z shape' };
      shape = seen;
    }
    if (seen === shape) lastShape = nowMs;
    if (latched) return { letter: null, busy: true, following: true, hint: `${shape} detected` };

    if (landmarks !== null) {
      handSize = distance(landmarks[0]!, landmarks[9]!, aspect);
      const tip = landmarks[TIP[shape]]!;
      const point: Point = [tip.x * aspect, tip.y];
      history = [...history.filter((s) => nowMs - s.ms <= HISTORY_MS), { point, ms: nowMs }];
      const earlier = history.find((s) => nowMs - s.ms <= MOVE_WINDOW_MS)!.point;
      if (Math.hypot(point[0] - earlier[0], point[1] - earlier[1]) > handSize * MOVE_DISTANCE) {
        lastMove = nowMs;
      }
    }

    if (nowMs - lastMove >= REST_MS) {
      const letter = match();
      if (letter !== null) {
        latched = true;
        return { letter, busy: true, following: true, hint: `${letter} detected` };
      }
    }
    const busy = !committed && nowMs - lastMove < BUSY_MS;
    return { letter: null, busy, following: true, hint: `${shape} shape: ${busy ? 'moving' : 'still'}` };
  };

  /** Call when a static letter is typed. Lasts until the handshape is released. */
  const commit = () => {
    if (shape !== null) committed = true;
  };

  return { step, reset, commit };
}
