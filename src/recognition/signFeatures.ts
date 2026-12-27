/**
 * Input for the v3 word model, following Preprocess in hoyso48's MIT notebook.
 * A frame holds x, y for 118 MediaPipe Holistic points; both hands come first
 * so the capture logic can measure hand movement as it does for v2.
 */
import type { WordPoint } from './wordFeatures';

const nums = (list: string) => list.split(' ').map(Number);
const LIPS = nums('0 61 185 40 39 37 267 269 270 409 291 146 91 181 84 17 314 405 321 375 78 191 80 81 82 13 312 311 310 415 95 88 178 87 14 317 402 318 324 308');
const NOSE = nums('1 2 98 327');
const RIGHT_EYE = nums('33 7 163 144 145 153 154 155 133 246 161 160 159 158 157 173');
const LEFT_EYE = nums('263 249 390 373 374 380 381 382 362 466 388 387 386 385 384 398');
const FACE = [...LIPS, ...NOSE, ...RIGHT_EYE, ...LEFT_EYE];
const HANDS = 42;

export const SIGN_POINT_COUNT = HANDS + FACE.length;
export const SIGN_FRAME_LENGTH = SIGN_POINT_COUNT * 2;
export const SIGN_CHANNELS = SIGN_POINT_COUNT * 6;
const MAX_FRAMES = 384;

/** The model's point order (lips, left hand, right hand, nose, eyes) as frame indexes. */
const ORDER = [
  ...LIPS.map((_, i) => HANDS + i),
  ...Array.from({ length: HANDS }, (_, i) => i),
  ...FACE.slice(LIPS.length).map((_, i) => HANDS + LIPS.length + i),
];
/** The notebook centres everything on face point 17. */
const CENTRE = HANDS + LIPS.indexOf(17);

export function extractSignFrame(
  face: readonly WordPoint[] | null,
  leftHand: readonly WordPoint[] | null,
  rightHand: readonly WordPoint[] | null,
): Float32Array {
  const frame = new Float32Array(SIGN_FRAME_LENGTH).fill(Number.NaN);
  const write = (index: number, point: WordPoint | undefined) => {
    if (point && Number.isFinite(point.x) && Number.isFinite(point.y)) {
      frame[index * 2] = point.x;
      frame[index * 2 + 1] = point.y;
    }
  };
  for (let i = 0; i < 21; i++) {
    write(i, leftHand?.[i]);
    write(21 + i, rightHand?.[i]);
  }
  for (let i = 0; i < FACE.length; i++) {
    write(HANDS + i, face?.[FACE[i]!]);
  }
  return frame;
}

/** Returns frames x 708 values (positions, 1-frame and 2-frame movement), or null. */
export function prepareSignWindow(frames: readonly Float32Array[]): Float32Array | null {
  if (frames.length < 3) return null;
  const used = frames.slice(0, MAX_FRAMES);
  const centre = [0, 1].map((axis) => {
    let sum = 0;
    let count = 0;
    for (const frame of frames) {
      const value = frame[CENTRE * 2 + axis]!;
      if (!Number.isNaN(value)) {
        sum += value;
        count++;
      }
    }
    return count === 0 ? 0.5 : sum / count;
  });
  const spread = [0, 1].map((axis) => {
    let sum = 0;
    let count = 0;
    const cx = centre[axis]!;
    for (const frame of used) {
      for (let p = 0; p < SIGN_POINT_COUNT; p++) {
        const d = frame[p * 2 + axis]! - cx;
        if (!Number.isNaN(d)) {
          sum += d * d;
          count++;
        }
      }
    }
    return count === 0 ? 0 : Math.sqrt(sum / count);
  });
  if (!(spread[0]! > 0 && spread[1]! > 0)) return null;

  const width = SIGN_FRAME_LENGTH;
  const out = new Float32Array(used.length * SIGN_CHANNELS);
  for (let t = 0; t < used.length; t++) {
    const frame = used[t]!;
    const nextFrame = used[t + 1];
    const laterFrame = used[t + 2];
    const base = t * SIGN_CHANNELS;
    for (let k = 0; k < SIGN_POINT_COUNT; k++) {
      const p = ORDER[k]!;
      for (let axis = 0; axis < 2; axis++) {
        const target = k * 2 + axis;
        const centreValue = centre[axis]!;
        const spreadValue = spread[axis]!;
        const value = (frame[p * 2 + axis]! - centreValue) / spreadValue;
        out[base + target] = Number.isNaN(value) ? 0 : value;
        if (nextFrame !== undefined) {
          const next = (nextFrame[p * 2 + axis]! - centreValue) / spreadValue;
          const diff = next - value;
          if (!Number.isNaN(diff)) out[base + width + target] = diff;
        }
        if (laterFrame !== undefined) {
          const later = (laterFrame[p * 2 + axis]! - centreValue) / spreadValue;
          const diff = later - value;
          if (!Number.isNaN(diff)) out[base + 2 * width + target] = diff;
        }
      }
    }
  }
  return out;
}
