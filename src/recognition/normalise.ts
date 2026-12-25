import { FEATURE_COUNT, HAND_POINT_COUNT, type Landmark } from './types';

/**
 * Turn 21 MediaPipe hand landmarks into the 63 features used by model v1.
 *
 * Must stay identical to ml/ishara_train_and_export.ipynb and legacy/ishara.html:
 *   1. multiply x and z by aspect = width / height
 *   2. subtract the wrist (point 0) from every point
 *   3. divide by the largest wrist-to-point distance
 *   4. flatten in point order as x, y, z
 *
 * Landmarks go in unmirrored (the preview mirror is CSS only).
 * Returns null when there is no usable hand: wrong point count, bad aspect,
 * non-finite coordinates, or zero hand size.
 */
export function normalise(points: Landmark[], aspect: number): Float32Array | null {
  if (!Array.isArray(points) || points.length !== HAND_POINT_COUNT) return null;
  if (!Number.isFinite(aspect) || aspect <= 0) return null;

  const wrist = points[0];
  if (wrist === undefined) return null;
  const wristX = wrist.x * aspect;
  const wristY = wrist.y;
  const wristZ = wrist.z * aspect;
  if (!Number.isFinite(wristX) || !Number.isFinite(wristY) || !Number.isFinite(wristZ)) {
    return null;
  }

  const centred = new Array<number>(FEATURE_COUNT);
  let size = 0;

  for (let i = 0; i < HAND_POINT_COUNT; i++) {
    const point = points[i];
    if (point === undefined) return null;

    const x = point.x * aspect - wristX;
    const y = point.y - wristY;
    const z = point.z * aspect - wristZ;
    const distance = Math.hypot(x, y, z);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(distance)) {
      return null;
    }
    if (distance > size) size = distance;

    const offset = i * 3;
    centred[offset] = x;
    centred[offset + 1] = y;
    centred[offset + 2] = z;
  }

  if (!(size > 0) || !Number.isFinite(size)) return null;

  const features = new Float32Array(FEATURE_COUNT);
  for (let k = 0; k < FEATURE_COUNT; k++) {
    const value = centred[k];
    features[k] = (value ?? 0) / size;
  }
  return features;
}
