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
import { fingerStraightness, isThumbOut, landmarkDistance } from './handShape';

export type Point = [x: number, y: number];
export type Path = Point[];
export type JZLetter = 'J' | 'Z';

/** Tuning values. Distances are in hand sizes (wrist to middle knuckle). */
const STRAIGHT = 0.78; // target finger may be slightly curved in camera tracking
const OTHER_STRAIGHT = 0.88; // reject another finger only when clearly extended
const MOVE_DISTANCE = 0.15;
const MOVE_WINDOW_MS = 250;
const REST_MS = 350;
const HISTORY_MS = 5000;
const GAP_MS = 350; // tolerated handshape dropout while still or after a stroke
const MOVING_GAP_MS = 1200; // tolerated dropout in the middle of a confirmed stroke
const MIN_SHAPE_FRAMES = 5; // ignore brief J/Z lookalikes while changing letters
const THUMB_OUT = 1.6; // thumb tip to pinky knuckle, above this the thumb is out
const J_DROP = 0.6;
const J_SWEEP = 0.3;
const J_HOOK = 0.1; // must curl back up after the bottom of the J
const J_HOOK_SWEEP = 0.1;
const J_SLOPE = 0.6; // the downward stroke is mostly vertical, not a diagonal
const Z_LEG = 0.25;
const Z_FALL = 0.15;

const TIP: Record<JZLetter, number> = { J: 20, Z: 8 };

/** Which motion letter this handshape can start. */
export function jzHandshape(hand: readonly Landmark[], aspect: number): JZLetter | null {
  const ratio = (tip: number) => fingerStraightness(hand, tip, aspect);
  const [index, middle, ring, pinky] = [8, 12, 16, 20].map(ratio);
  const indexUp = index > STRAIGHT;
  const middleUp = middle > OTHER_STRAIGHT;
  const ringUp = ring > OTHER_STRAIGHT;
  const pinkyUp = pinky > STRAIGHT;
  const pinkyOut = pinky > OTHER_STRAIGHT;
  const indexOut = index > OTHER_STRAIGHT;

  // Y (pinky + thumb) has the thumb stuck out, which I/J do not have.
  const thumbOut = isThumbOut(hand, aspect, THUMB_OUT);

  // Only a clear single-finger shape starts a J/Z stroke. Other fingers may
  // be partly folded as long as they are not clearly extended, so real camera
  // poses are not rejected for imperfect curling.
  if (pinkyUp && !indexOut && !middleUp && !ringUp) {
    return thumbOut ? null : 'J';
  }
  if (indexUp && !pinkyOut && !middleUp && !ringUp) return 'Z';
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
      Math.abs(l.dx) >= leg && Math.abs(l.dy) < Math.abs(l.dx) * 1.8;
    return (
      flat(firstLeg) &&
      flat(lastLeg) &&
      Math.abs(middle.dx) >= leg &&
      middle.dy >= handSize * Z_FALL
    );
  });
}

export type JZInput = { nowMs: number; landmarks: readonly Landmark[] | null; aspect: number };

export type JZResult = {
  /** Letter recognised on this frame. */
  letter: JZLetter | null;
  /** True after a match while the handshape is still held (block duplicate static letters). */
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
  let shapeFrames = 0;
  let handSize = 0;
  let latched = false;

  const reset = () => {
    shape = null;
    history = [];
    lastMove = -Infinity;
    shapeFrames = 0;
    latched = false;
  };

  const match = (): JZLetter | null => {
    if (
      shape === null ||
      latched ||
      shapeFrames < MIN_SHAPE_FRAMES ||
      lastMove === -Infinity
    ) {
      return null;
    }
    const path = history.map((s) => s.point);
    const found = shape === 'J' ? isJStroke(path, handSize) : isZStroke(path, handSize);
    return found ? shape : null;
  };

  const step = ({ nowMs, landmarks, aspect }: JZInput): JZResult => {
    const seen = landmarks === null ? null : jzHandshape(landmarks, aspect);
    // While tracing a confirmed stroke, tolerate handshape flicker; for a
    // fresh or already emitted shape release quickly so brief transition
    // lookalikes cannot capture a letter and nothing blocks for over a second.
    const resting = nowMs - lastMove >= REST_MS;
    const confirmed = shapeFrames >= MIN_SHAPE_FRAMES;
    const tolerated = latched || resting || !confirmed ? GAP_MS : MOVING_GAP_MS;

    if (shape !== null && seen !== shape && nowMs - lastShape > tolerated) {
      const letter = match();
      reset();
      return { letter, busy: false, following: false, hint: letter ? `${letter} detected` : 'no J/Z shape' };
    }
    if (shape === null) {
      if (seen === null) return { letter: null, busy: false, following: false, hint: 'no J/Z shape' };
      shape = seen;
      shapeFrames = 0;
    }
    if (seen === shape) {
      lastShape = nowMs;
      shapeFrames += 1;
    }
    if (latched) return { letter: null, busy: true, following: true, hint: `${shape} detected` };

    if (landmarks !== null) {
      handSize = landmarkDistance(landmarks[0]!, landmarks[9]!, aspect);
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
    const tracing = nowMs - lastMove < REST_MS;
    return {
      letter: null,
      busy: false,
      following: true,
      hint: `${shape} shape: ${tracing ? 'moving' : 'still'}`,
    };
  };

  return { step, reset };
}
