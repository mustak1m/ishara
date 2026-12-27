/**
 * J and Z recogniser for Letters mode. Pure and rule based (not a trained model).
 *
 * While only the pinky (J) or only the index finger (Z) is extended and the
 * other fingers are clearly curled, the fingertip path of the last few
 * seconds is kept. When the tip rests, or the hand leaves, the path is checked:
 *   J: a downward stroke followed by an upward sideways hook.
 *   Z: three sideways legs that alternate, the middle one going down.
 * Extra movement before the letter does not matter, and either mirroring works.
 */
import type { Landmark } from './types';

export type Point = [x: number, y: number];
export type Path = Point[];
export type JZLetter = 'J' | 'Z';

/** Tuning values. Distances are in hand sizes (wrist to middle knuckle). */
const STRAIGHT = 0.85; // knuckle-to-tip distance / finger length
const CURLED = 0.6; // below this a non-target finger is clearly folded in
const MOVE_DISTANCE = 0.2;
const MOVE_WINDOW_MS = 250;
const REST_MS = 350;
const BUSY_MS = 1200; // no static letters this long after movement
const HISTORY_MS = 5000;
const GAP_MS = 350; // tolerated handshape dropout while still
const MOVING_GAP_MS = 1200; // tolerated dropout in the middle of a stroke
const THUMB_OUT = 1.35; // thumb tip to pinky knuckle, above this the thumb is out
const J_DROP = 0.6;
const J_SWEEP = 0.3;
const J_HOOK = 0.15; // must curl back up after the bottom of the J
const J_HOOK_SWEEP = 0.15;
const J_SLOPE = 0.6; // the downward stroke is mostly vertical, not a diagonal
const Z_LEG = 0.4;
const Z_FALL = 0.3;

const TIP: Record<JZLetter, number> = { J: 20, Z: 8 };

function distance(a: Landmark, b: Landmark, aspect: number): number {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y, (a.z - b.z) * aspect);
}

/** Straightness works whichever way the finger points, including at the camera. */
function fingerStraightness(hand: readonly Landmark[], tip: number, aspect: number): number {
  const bone = (i: number) => distance(hand[i]!, hand[i + 1]!, aspect);
  const length = bone(tip - 3) + bone(tip - 2) + bone(tip - 1);
  return length > 0 ? distance(hand[tip - 3]!, hand[tip]!, aspect) / length : 0;
}

/** Which motion letter this handshape can start. */
export function jzHandshape(hand: readonly Landmark[], aspect: number): JZLetter | null {
  const ratio = (tip: number) => fingerStraightness(hand, tip, aspect);
  const index = ratio(8);
  const middle = ratio(12);
  const ring = ratio(16);
  const pinky = ratio(20);
  const extended = (value: number) => value > STRAIGHT;
  const curled = (value: number) => value < CURLED;

  // Y (pinky + thumb) and L (index + thumb) have the thumb stuck out.
  const palmSize = distance(hand[0]!, hand[9]!, aspect);
  const thumbOut =
    palmSize > 0 &&
    distance(hand[4]!, hand[17]!, aspect) > palmSize * THUMB_OUT;

  // Only a clear single-finger shape is a J/Z base. Half-curled fingers and
  // open/spread hands stay with the static letter model instead of starting
  // a J/Z stroke or blocking other letters.
  if (
    extended(pinky) &&
    curled(index) &&
    curled(middle) &&
    curled(ring) &&
    !thumbOut
  ) {
    return 'J';
  }
  if (
    extended(index) &&
    curled(pinky) &&
    curled(middle) &&
    curled(ring) &&
    !thumbOut
  ) {
    return 'Z';
  }
  return null;
}

/** I and J share a handshape and only J moves, so the rule can be loose. */
export function isJStroke(path: Path, handSize: number): boolean {
  if (path.length < 3) return false;
  let top = Infinity;
  let topIndex = 0;
  let bottomTopIndex = 0;
  let drop = 0;
  let bottomIndex = -1;
  for (let i = 0; i < path.length; i++) {
    const y = path[i]![1];
    if (y < top) {
      top = y;
      topIndex = i;
    }
    const currentDrop = y - top;
    if (currentDrop > drop) {
      drop = currentDrop;
      bottomIndex = i;
      bottomTopIndex = topIndex;
    }
  }
  if (bottomIndex < 0 || drop < handSize * J_DROP) return false;

  let minX = Infinity;
  let maxX = -Infinity;
  for (const [x] of path) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
  }
  if (maxX - minX < handSize * J_SWEEP) return false;

  const topPoint = path[bottomTopIndex]!;
  const bottom = path[bottomIndex]!;
  if (Math.abs(bottom[0] - topPoint[0]) > drop * J_SLOPE) return false;

  // A plain downward swipe is not a J: after the bottom the tip must hook up
  // and sideways.
  let rise = 0;
  let hookSweep = 0;
  for (let i = bottomIndex + 1; i < path.length; i++) {
    const [x, y] = path[i]!;
    rise = Math.max(rise, bottom[1] - y);
    hookSweep = Math.max(hookSweep, Math.abs(x - bottom[0]));
  }
  return rise >= handSize * J_HOOK && hookSweep >= handSize * J_HOOK_SWEEP;
}

/** Looks for a zigzag from any starting point, so movement before the Z is ignored. */
export function isZStroke(path: Path, handSize: number): boolean {
  for (let start = 0; start <= path.length - 4; start++) {
    if (hasZigzag(path, start, handSize)) return true;
  }
  return false;
}

/** Split the path where it turns back sideways, then look for a zigzag. */
function hasZigzag(path: Path, start: number, handSize: number): boolean {
  const leg = handSize * Z_LEG;
  const first = path[start]!;
  const turns: Point[] = [first];
  let far = first;
  let direction = 0;
  for (let index = start; index < path.length; index++) {
    const point = path[index]!;
    const [x] = point;
    if (direction === 0) {
      if (Math.abs(x - first[0]) >= leg) {
        direction = Math.sign(x - first[0]);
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
    const firstLeg = legs[i - 1];
    const lastLeg = legs[i + 1];
    if (firstLeg === undefined || lastLeg === undefined) return false;
    const flat = (l: { dx: number; dy: number }) =>
      Math.abs(l.dx) >= leg && Math.abs(l.dy) < Math.abs(l.dx) * 0.75;
    return flat(firstLeg) && flat(lastLeg) && Math.abs(middle.dx) >= leg && middle.dy >= handSize * Z_FALL;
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
  /** Movement timestamp already checked while resting (avoids re-running the matcher). */
  let checkedMove = -Infinity;

  const reset = () => {
    shape = null;
    history = [];
    lastMove = -Infinity;
    latched = false;
    committed = false;
    checkedMove = -Infinity;
  };

  const match = (): JZLetter | null => {
    if (shape === null || latched || committed || lastMove === -Infinity) return null;
    if (lastMove === checkedMove) return null;
    checkedMove = lastMove;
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
      while (history.length > 0 && nowMs - history[0]!.ms > HISTORY_MS) {
        history.shift();
      }
      history.push({ point, ms: nowMs });
      let earlier = point;
      for (let i = 0; i < history.length; i++) {
        if (nowMs - history[i]!.ms <= MOVE_WINDOW_MS) {
          earlier = history[i]!.point;
          break;
        }
      }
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
