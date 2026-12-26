import {
  POSE_POINTS,
  WORD_FEATURE_COUNT,
  WORD_FRAME_LENGTH,
  WORD_POINT_COUNT,
  WORD_SEQ,
} from './wordTypes';

export type WordPoint = { x: number; y: number };

export type WordLandmarkSource = {
  /** Holistic pose landmarks (at least indices 0..16 when present). */
  pose: readonly WordPoint[] | null;
  /** First detected left hand (21 landmarks) or null. */
  leftHand: readonly WordPoint[] | null;
  /** First detected right hand (21 landmarks) or null. */
  rightHand: readonly WordPoint[] | null;
};

/** Raw per-frame features for the word model: 49 points x (x, y), point-major:
 * left hand 0-20, right hand 21-41, pose [0,11,12,13,14,15,16] 42-48.
 * Missing points are NaN so the window preprocessor can mask them exactly
 * like the Kaggle pipeline.
 */
export { WORD_FRAME_LENGTH };

function finitePoint(point: WordPoint | undefined): point is WordPoint {
  return (
    point !== undefined &&
    Number.isFinite(point.x) &&
    Number.isFinite(point.y)
  );
}

function writePoint(
  frame: Float32Array,
  index: number,
  point: WordPoint | undefined,
): void {
  if (!finitePoint(point)) return;
  frame[index * 2] = point.x;
  frame[index * 2 + 1] = point.y;
}

/** Extract one 98-value landmark frame from a MediaPipe Holistic result. */
export function extractWordFrame(source: WordLandmarkSource): Float32Array {
  const frame = new Float32Array(WORD_FRAME_LENGTH);
  frame.fill(Number.NaN);

  if (source.leftHand && source.leftHand.length >= 21) {
    for (let i = 0; i < 21; i++) {
      writePoint(frame, i, source.leftHand[i]);
    }
  }
  if (source.rightHand && source.rightHand.length >= 21) {
    for (let i = 0; i < 21; i++) {
      writePoint(frame, 21 + i, source.rightHand[i]);
    }
  }
  if (source.pose) {
    for (let i = 0; i < POSE_POINTS.length; i++) {
      const poseIndex = POSE_POINTS[i];
      if (poseIndex === undefined) continue;
      writePoint(frame, 42 + i, source.pose[poseIndex]);
    }
  }
  return frame;
}

/** True when either hand has at least one visible x landmark (notebook rule). */
export function frameHasHand(frame: ArrayLike<number>): boolean {
  const limit = 42 * 2;
  for (let i = 0; i < limit; i += 2) {
    const x = frame[i];
    if (x !== undefined && !Number.isNaN(x)) return true;
  }
  return false;
}

/** NumPy-style round-half-to-even used by `np.linspace(...).round()`. */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const difference = value - floor;
  if (Math.abs(difference - 0.5) < 1e-12) {
    return floor % 2 === 0 ? floor : floor + 1;
  }
  return Math.round(value);
}

/**
 * Turn a set of raw landmark frames into the 32 x 198 feature tensor used by
 * the word model. Matches `preprocess` + `features` in the supplied notebook:
 * drop frames without a hand (need at least 3), scale x by the video aspect
 * ratio, centre on the shoulders, divide by shoulder width, resample to 32
 * frames, then emit positions, hand-present flags and per-frame movement.
 *
 * Returns null when the frames cannot be normalised (too few hands, missing
 * shoulders, or zero shoulder width).
 */
export function prepareWordWindow(
  frames: readonly Float32Array[],
  aspect: number,
): Float32Array | null {
  if (!Number.isFinite(aspect) || aspect <= 0) {
    throw new RangeError('word aspect ratio must be a positive finite number');
  }
  if (frames.length === 0) return null;

  const kept: Float32Array[] = [];
  for (const frame of frames) {
    if (frame.length !== WORD_FRAME_LENGTH) {
      throw new Error(
        `word frame must have ${WORD_FRAME_LENGTH} values; received ${frame.length}`,
      );
    }
    if (!frameHasHand(frame)) continue;
    const copy = new Float32Array(frame);
    for (let i = 0; i < copy.length; i += 2) {
      const x = copy[i];
      if (x !== undefined && !Number.isNaN(x)) copy[i] = x * aspect;
    }
    kept.push(copy);
  }
  if (kept.length < 3) return null;

  // Shoulders are points 43 (pose 11) and 44 (pose 12). The notebook takes
  // the mean of every non-NaN shoulder coordinate across the kept frames.
  const shoulderIndexes = [43, 44] as const;
  let sumX = 0;
  let sumY = 0;
  let countX = 0;
  let countY = 0;
  for (const frame of kept) {
    for (const pointIndex of shoulderIndexes) {
      const x = frame[pointIndex * 2];
      const y = frame[pointIndex * 2 + 1];
      if (x !== undefined && !Number.isNaN(x)) {
        sumX += x;
        countX++;
      }
      if (y !== undefined && !Number.isNaN(y)) {
        sumY += y;
        countY++;
      }
    }
  }
  if (countX === 0 || countY === 0) return null;
  const centreX = sumX / countX;
  const centreY = sumY / countY;
  if (!Number.isFinite(centreX) || !Number.isFinite(centreY)) return null;

  let widthSum = 0;
  let widthCount = 0;
  for (const frame of kept) {
    const leftX = frame[43 * 2];
    const leftY = frame[43 * 2 + 1];
    const rightX = frame[44 * 2];
    const rightY = frame[44 * 2 + 1];
    if (
      leftX === undefined ||
      leftY === undefined ||
      rightX === undefined ||
      rightY === undefined ||
      Number.isNaN(leftX) ||
      Number.isNaN(leftY) ||
      Number.isNaN(rightX) ||
      Number.isNaN(rightY)
    ) {
      continue;
    }
    widthSum += Math.hypot(leftX - rightX, leftY - rightY);
    widthCount++;
  }
  if (widthCount === 0) return null;
  const width = widthSum / widthCount;
  if (!(width > 0) || !Number.isFinite(width)) return null;

  for (const frame of kept) {
    for (let i = 0; i < frame.length; i += 2) {
      const x = frame[i];
      const y = frame[i + 1];
      if (x !== undefined && !Number.isNaN(x)) {
        frame[i] = (x - centreX) / width;
      }
      if (y !== undefined && !Number.isNaN(y)) {
        frame[i + 1] = (y - centreY) / width;
      }
    }
  }

  const resampled: Float32Array[] = [];
  const last = kept.length - 1;
  for (let i = 0; i < WORD_SEQ; i++) {
    const position = roundHalfEven((i * last) / (WORD_SEQ - 1));
    const frame = kept[Math.min(last, Math.max(0, position))];
    if (frame === undefined) throw new Error('resampling index out of range');
    resampled.push(frame);
  }

  const features = new Float32Array(WORD_SEQ * WORD_FEATURE_COUNT);
  for (let t = 0; t < WORD_SEQ; t++) {
    const frame = resampled[t];
    const previous = t > 0 ? resampled[t - 1] : null;
    if (frame === undefined) throw new Error('missing resampled frame');
    const base = t * WORD_FEATURE_COUNT;

    let leftSeen = false;
    let rightSeen = false;
    for (let point = 0; point < WORD_POINT_COUNT; point++) {
      const rawX = frame[point * 2];
      const rawY = frame[point * 2 + 1];
      const seen = rawX !== undefined && !Number.isNaN(rawX);
      const x = rawX !== undefined && !Number.isNaN(rawX) ? rawX : 0;
      const y = rawY !== undefined && !Number.isNaN(rawY) ? rawY : 0;

      features[base + point * 2] = x;
      features[base + point * 2 + 1] = y;

      if (seen) {
        if (point < 21) leftSeen = true;
        else if (point < 42) rightSeen = true;
      }

      if (t > 0 && previous !== null && seen) {
        const prevX = previous[point * 2];
        const prevY = previous[point * 2 + 1];
        const prevSeen = prevX !== undefined && !Number.isNaN(prevX);
        if (prevSeen) {
          const px = prevX ?? 0;
          const py = prevY !== undefined && !Number.isNaN(prevY) ? prevY : 0;
          features[base + 100 + point * 2] = x - px;
          features[base + 100 + point * 2 + 1] = y - py;
        }
      }
    }
    features[base + 98] = leftSeen ? 1 : 0;
    features[base + 99] = rightSeen ? 1 : 0;
  }
  return features;
}
