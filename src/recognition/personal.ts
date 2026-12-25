import { FEATURE_COUNT, LETTER_CLASSES } from './types';

/** Samples collected per letter by "Teach my hand". */
export const PERSONAL_SAMPLE_COUNT = 40;
/** Nearest-sample Euclidean distance must be strictly below this to blend. */
export const PERSONAL_DISTANCE_LIMIT = 0.45;
/** Weight kept from the frozen model when a personal sample matches. */
export const PERSONAL_MODEL_WEIGHT = 0.4;
/** Weight added on the matched letter. */
export const PERSONAL_MATCH_WEIGHT = 0.6;

/**
 * One taught landmark feature vector (63 numbers) labelled with its letter.
 * Stored only in the user's browser; never uploaded or logged.
 */
export type PersonalSample = {
  letter: string;
  features: number[];
};

export type NearestPersonalSample = {
  sample: PersonalSample;
  distance: number;
};

function validateProbabilities(probabilities: readonly number[]): void {
  if (probabilities.length !== LETTER_CLASSES.length) {
    throw new Error(
      `probabilities must have ${LETTER_CLASSES.length} values; received ${probabilities.length}`,
    );
  }
  for (let i = 0; i < probabilities.length; i++) {
    const value = probabilities[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new Error(`probabilities[${i}] must be finite`);
    }
  }
}

function validateFeatures(features: ArrayLike<number>): void {
  if (features.length !== FEATURE_COUNT) {
    throw new Error(
      `features must have ${FEATURE_COUNT} values; received ${features.length}`,
    );
  }
  for (let i = 0; i < features.length; i++) {
    const value = features[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new Error(`features[${i}] must be finite`);
    }
  }
}

/** True when `value` is a valid personal sample from untrusted storage. */
export function isValidPersonalSample(value: unknown): value is PersonalSample {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  const letter = record['letter'];
  const features = record['features'];
  if (typeof letter !== 'string' || !LETTER_CLASSES.includes(letter)) return false;
  if (!Array.isArray(features) || features.length !== FEATURE_COUNT) return false;
  for (let i = 0; i < FEATURE_COUNT; i++) {
    const entry: unknown = features[i];
    if (typeof entry !== 'number' || !Number.isFinite(entry)) return false;
  }
  return true;
}

/**
 * Parse untrusted stored data into valid personal samples, dropping malformed
 * entries. Returns a fresh array with copied feature vectors.
 */
export function parsePersonalSamples(raw: unknown): PersonalSample[] {
  if (!Array.isArray(raw)) return [];
  const samples: PersonalSample[] = [];
  for (const entry of raw) {
    if (!isValidPersonalSample(entry)) continue;
    samples.push({ letter: entry.letter, features: Array.from(entry.features) });
  }
  return samples;
}

/**
 * Find the nearest stored sample to `features` by Euclidean distance.
 * Exact distance ties keep the earlier sample, as in the prototype loop.
 */
export function nearestPersonalSample(
  features: ArrayLike<number>,
  samples: readonly PersonalSample[],
): NearestPersonalSample | null {
  validateFeatures(features);
  let best: PersonalSample | null = null;
  let bestDistanceSquared = Number.POSITIVE_INFINITY;

  for (const sample of samples) {
    if (
      !LETTER_CLASSES.includes(sample.letter) ||
      sample.features.length !== FEATURE_COUNT
    ) {
      continue;
    }
    let squared = 0;
    for (let i = 0; i < FEATURE_COUNT; i++) {
      const difference = (features[i] ?? 0) - (sample.features[i] ?? 0);
      squared += difference * difference;
    }
    if (squared < bestDistanceSquared) {
      bestDistanceSquared = squared;
      best = sample;
    }
  }

  if (best === null) return null;
  return { sample: best, distance: Math.sqrt(bestDistanceSquared) };
}

/**
 * Blend model probabilities with the nearest personal sample.
 *
 * If the nearest sample is within PERSONAL_DISTANCE_LIMIT (strictly less than
 * 0.45, as in the prototype), every model probability is multiplied by 0.4 and
 * 0.6 is added to the matched letter's probability. Otherwise the model
 * probabilities are returned unchanged (as a fresh copy). Pure: neither the
 * probabilities, features nor samples are mutated.
 */
export function blendPersonalSamples(
  probabilities: readonly number[],
  features: ArrayLike<number>,
  samples: readonly PersonalSample[],
): number[] {
  validateProbabilities(probabilities);
  const nearest = nearestPersonalSample(features, samples);
  if (nearest === null || nearest.distance >= PERSONAL_DISTANCE_LIMIT) {
    return Array.from(probabilities);
  }
  const classIndex = LETTER_CLASSES.indexOf(nearest.sample.letter);
  if (classIndex < 0) return Array.from(probabilities);

  const blended = probabilities.map((value) => value * PERSONAL_MODEL_WEIGHT);
  blended[classIndex] = (blended[classIndex] ?? 0) + PERSONAL_MATCH_WEIGHT;
  return blended;
}

/** Replace the stored samples for one letter, keeping other letters in place. */
export function replaceLetterSamples(
  samples: readonly PersonalSample[],
  letter: string,
  batch: readonly PersonalSample[],
): PersonalSample[] {
  if (!LETTER_CLASSES.includes(letter)) {
    throw new Error(`letter must be one of the 24 classes; received ${letter}`);
  }
  const kept = samples.filter((sample) => sample.letter !== letter);
  const replacement: PersonalSample[] = [];
  for (const sample of batch) {
    validateFeatures(sample.features);
    replacement.push({ letter, features: Array.from(sample.features) });
  }
  return [...kept, ...replacement];
}

/** Sorted unique letters that have at least one stored sample. */
export function taughtLetters(samples: readonly PersonalSample[]): string[] {
  return [...new Set(samples.map((sample) => sample.letter))].sort();
}
