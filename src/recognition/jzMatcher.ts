/**
 * J and Z recogniser for Letters mode. Pure (no React or browser APIs).
 *
 * J: only the pinky extended, pinky tip draws down and hooks back up.
 * Z: only the index extended, index tip draws across, diagonal, across.
 *
 * A stroke starts when the tracked fingertip moves, and ends when it rests,
 * the handshape is dropped or the hand leaves. The stroke is compared with
 * ideal shapes built in code; it is not a trained model.
 */
import type { Landmark } from './types';

export type Point = [x: number, y: number];
export type Path = Point[];
export type JZLetter = 'J' | 'Z';

/** Tuning values. Distances are in hand sizes (wrist to middle knuckle). */
const MOVE_WINDOW_MS = 250;
const MOVE_DISTANCE = 0.3;
const REST_MS = 450; // long enough to survive the pauses at Z's corners
const GAP_MS = 350; // tolerated tracking or handshape dropout
const J_TWIST_MS = 1200; // the wrist twist in J hides the pinky-only shape
const J_DROP = 0.45;
const J_SWEEP = 0.25;
const MAX_STROKE_MS = 4000;
const MIN_STROKE_SIZE = 0.7;
const MIN_STROKE_POINTS = 6;
const MAX_DISTANCE = 0.13; // mean point distance on a unit-sized stroke
const SAMPLES = 32;

const TIP: Record<JZLetter, number> = { J: 20, Z: 8 };

function distance(a: Landmark, b: Landmark, aspect: number): number {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y, (a.z - b.z) * aspect);
}

/** Which motion letter this handshape can start, ignoring the thumb. */
export function jzHandshape(hand: readonly Landmark[], aspect: number): JZLetter | null {
  const wrist = hand[0]!;
  const extended = (tip: number) =>
    distance(hand[tip]!, wrist, aspect) > distance(hand[tip - 2]!, wrist, aspect) * 1.15;
  const [index, middle, ring, pinky] = [8, 12, 16, 20].map(extended);
  if (middle || ring) return null;
  if (pinky && !index) return 'J';
  if (index && !pinky) return 'Z';
  return null;
}

/** Evenly spaced points along the path, centred, with the longer side = 1. */
function prepare(path: Path): Path {
  const lengths = [0];
  for (let i = 1; i < path.length; i++) {
    lengths.push(lengths[i - 1]! + Math.hypot(path[i]![0] - path[i - 1]![0], path[i]![1] - path[i - 1]![1]));
  }
  const total = lengths[lengths.length - 1]!;
  let segment = 1;
  const even: Path = Array.from({ length: SAMPLES }, (_, k): Point => {
    const target = (total * k) / (SAMPLES - 1);
    while (segment < path.length - 1 && lengths[segment]! < target) segment++;
    const a = path[segment - 1]!;
    const b = path[segment]!;
    const span = lengths[segment]! - lengths[segment - 1]!;
    const t = span === 0 ? 0 : Math.min(1, (target - lengths[segment - 1]!) / span);
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  });
  const xs = even.map((p) => p[0]);
  const ys = even.map((p) => p[1]);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const size = Math.max(maxX - minX, maxY - minY) || 1;
  return even.map(([x, y]): Point => [(x - (minX + maxX) / 2) / size, (y - (minY + maxY) / 2) / size]);
}

/** Dynamic time warping distance, averaged over the longer path. */
function dtw(a: Path, b: Path): number {
  let previous = [0, ...new Array<number>(b.length).fill(Infinity)];
  for (const p of a) {
    const row = [Infinity];
    for (let j = 1; j <= b.length; j++) {
      const q = b[j - 1]!;
      row.push(Math.hypot(p[0] - q[0], p[1] - q[1]) + Math.min(previous[j]!, row[j - 1]!, previous[j - 1]!));
    }
    previous = row;
  }
  return previous[b.length]! / Math.max(a.length, b.length);
}

// Image coordinates (y down), drawn as the signer reads them; mirrors are tried too.
const J_SHAPE: Path = [[1, 0], [1, 0.35], [1, 0.7], [0.85, 0.92], [0.55, 1], [0.2, 0.92], [0, 0.65]];
const Z_SHAPE: Path = [[0, 0], [1, 0], [0, 1], [1, 1]];
const stretch = (path: Path, width: number): Path => path.map(([x, y]): Point => [x * width, y]);
const TEMPLATES: Record<JZLetter, Path[]> = {
  J: [0.4, 0.6, 0.85].map((w) => prepare(stretch(J_SHAPE, w))),
  Z: [0.7, 1, 1.4].map((w) => prepare(stretch(Z_SHAPE, w))),
};

/**
 * I and J share a handshape and only J moves, so J just needs a clear downward
 * movement plus some sideways travel, however the wrist turns.
 */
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

/** True when the stroke looks like the given letter, in either mirroring. */
export function matchesStroke(path: Path, letter: JZLetter): boolean {
  if (path.length < MIN_STROKE_POINTS) return false;
  const stroke = prepare(path);
  if (letter === 'J') {
    // A J must hook back up, otherwise a plain "L" movement would pass.
    const ys = stroke.map((p) => p[1]);
    const height = Math.max(...ys) - Math.min(...ys);
    if (Math.max(...ys) - ys[ys.length - 1]! < height * 0.12) return false;
  }
  return [stroke, stroke.map(([x, y]): Point => [-x, y])].some((candidate) =>
    TEMPLATES[letter].some((template) => dtw(candidate, template) <= MAX_DISTANCE),
  );
}

export type JZInput = { nowMs: number; landmarks: readonly Landmark[] | null; aspect: number };

export type JZResult = {
  /** Letter recognised on this frame. */
  letter: JZLetter | null;
  /** True while tracing, and after a match until the handshape is released. */
  busy: boolean;
  /** True while a J or Z handshape is being followed. */
  following: boolean;
};

type Sample = { point: Point; ms: number };

export function createJZCapturer() {
  let shape: JZLetter | null = null;
  let recent: Sample[] = [];
  let stroke: Path = [];
  let strokeStart = 0;
  let lastMove = 0;
  let lastShape = 0;
  let handSize = 0;
  let latched = false;

  const reset = () => {
    shape = null;
    recent = [];
    stroke = [];
    latched = false;
  };

  const finish = (): JZLetter | null => {
    const path = stroke;
    stroke = [];
    if (shape === null || path.length === 0) return null;
    if (shape === 'J') return isJStroke(path, handSize) ? 'J' : null;
    const xs = path.map((p) => p[0]);
    const ys = path.map((p) => p[1]);
    const size = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
    return size >= handSize * MIN_STROKE_SIZE && matchesStroke(path, shape) ? shape : null;
  };

  const step = ({ nowMs, landmarks, aspect }: JZInput): JZResult => {
    const seen = landmarks === null ? null : jzHandshape(landmarks, aspect);

    if (shape !== null && (seen !== shape && nowMs - lastShape > (shape === 'J' && stroke.length > 0 ? J_TWIST_MS : GAP_MS))) {
      const letter = latched ? null : finish();
      reset();
      return { letter, busy: false, following: false };
    }
    if (shape === null) {
      if (seen === null) return { letter: null, busy: false, following: false };
      shape = seen;
      lastShape = nowMs;
    }
    if (seen === shape) lastShape = nowMs;
    if (latched) return { letter: null, busy: true, following: true };

    if (landmarks !== null) {
      handSize = distance(landmarks[0]!, landmarks[9]!, aspect);
      const tip = landmarks[TIP[shape]]!;
      const point: Point = [tip.x * aspect, tip.y];
      recent = [...recent.filter((s) => nowMs - s.ms <= MOVE_WINDOW_MS), { point, ms: nowMs }];
      const first = recent[0]!.point;
      const moving = Math.hypot(point[0] - first[0], point[1] - first[1]) > handSize * MOVE_DISTANCE;
      if (stroke.length === 0) {
        if (moving) {
          stroke = recent.map((s) => s.point);
          strokeStart = lastMove = nowMs;
        }
      } else {
        stroke.push(point);
        if (moving) lastMove = nowMs;
      }
    }

    if (stroke.length > 0 && (nowMs - lastMove >= REST_MS || nowMs - strokeStart >= MAX_STROKE_MS)) {
      const letter = finish();
      latched = letter !== null;
      return { letter, busy: latched, following: true };
    }
    return { letter: null, busy: stroke.length > 0, following: true };
  };

  return { step, reset };
}
