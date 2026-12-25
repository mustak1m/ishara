import { describe, expect, it } from 'vitest';
import {
  blendPersonalSamples,
  isValidPersonalSample,
  nearestPersonalSample,
  parsePersonalSamples,
  PERSONAL_DISTANCE_LIMIT,
  PERSONAL_MATCH_WEIGHT,
  PERSONAL_MODEL_WEIGHT,
  PERSONAL_SAMPLE_COUNT,
  replaceLetterSamples,
  taughtLetters,
  type PersonalSample,
} from '../src/recognition/personal';
import { FEATURE_COUNT, LETTER_CLASSES } from '../src/recognition/types';

function zeroFeatures(): number[] {
  return new Array<number>(FEATURE_COUNT).fill(0);
}

function sampleAt(letter: string, distance: number): PersonalSample {
  const features = zeroFeatures();
  features[0] = distance;
  return { letter, features };
}

function probabilities(entries: Record<string, number>): number[] {
  const values = new Array<number>(LETTER_CLASSES.length).fill(0);
  for (const [letter, value] of Object.entries(entries)) {
    const index = LETTER_CLASSES.indexOf(letter);
    expect(index).toBeGreaterThanOrEqual(0);
    values[index] = value;
  }
  return values;
}

describe('personal sample constants', () => {
  it('matches the prototype behaviour reference', () => {
    expect(PERSONAL_SAMPLE_COUNT).toBe(40);
    expect(PERSONAL_DISTANCE_LIMIT).toBe(0.45);
    expect(PERSONAL_MODEL_WEIGHT).toBe(0.4);
    expect(PERSONAL_MATCH_WEIGHT).toBe(0.6);
    expect(PERSONAL_MODEL_WEIGHT + PERSONAL_MATCH_WEIGHT).toBeCloseTo(1, 12);
  });
});

describe('nearestPersonalSample', () => {
  it('returns null when there are no samples', () => {
    expect(nearestPersonalSample(zeroFeatures(), [])).toBeNull();
  });

  it('picks the sample with the smallest Euclidean distance', () => {
    const samples = [
      sampleAt('A', 0.3),
      sampleAt('C', 0.1),
      sampleAt('B', 0.2),
    ];
    const nearest = nearestPersonalSample(zeroFeatures(), samples);
    expect(nearest?.sample.letter).toBe('C');
    expect(nearest?.distance).toBeCloseTo(0.1, 12);
  });

  it('computes distance across all 63 features', () => {
    const features = new Array<number>(FEATURE_COUNT).fill(0);
    features[62] = 3;
    const sample: PersonalSample = {
      letter: 'L',
      features: new Array<number>(FEATURE_COUNT).fill(0),
    };
    sample.features[62] = 4;
    expect(nearestPersonalSample(features, [sample])?.distance).toBeCloseTo(1, 12);
  });

  it('keeps the earlier sample on an exact distance tie', () => {
    const tieA = sampleAt('A', 0.2);
    const tieC = { ...sampleAt('C', 0.2), features: zeroFeatures() };
    tieC.features[1] = 0.2;
    const nearest = nearestPersonalSample(zeroFeatures(), [tieA, tieC]);
    expect(nearest?.sample.letter).toBe('A');
    expect(nearest?.distance).toBeCloseTo(0.2, 12);
  });

  it('skips malformed samples and validates the input features', () => {
    const bad: PersonalSample = { letter: 'J', features: zeroFeatures() };
    const short: PersonalSample = { letter: 'A', features: [0, 0] };
    const good = sampleAt('B', 0.4);
    expect(nearestPersonalSample(zeroFeatures(), [bad, short, good])?.sample.letter).toBe('B');
    expect(() => nearestPersonalSample([0, 1], [good])).toThrow(
      /features must have 63 values; received 2/,
    );
    const nan = zeroFeatures();
    nan[5] = Number.NaN;
    expect(() => nearestPersonalSample(nan, [good])).toThrow(/features\[5\] must be finite/);
  });
});

describe('blendPersonalSamples', () => {
  it('returns an unchanged copy when there are no samples', () => {
    const probs = probabilities({ A: 0.7, B: 0.3 });
    const blended = blendPersonalSamples(probs, zeroFeatures(), []);
    expect(blended).toEqual(probs);
    expect(blended).not.toBe(probs);
  });

  it('blends 0.4 x model + 0.6 on the nearest sample letter', () => {
    const probs = probabilities({ A: 0.5, B: 0.3, C: 0.2 });
    const blended = blendPersonalSamples(probs, zeroFeatures(), [sampleAt('C', 0.2)]);

    expect(blended[LETTER_CLASSES.indexOf('A')]).toBeCloseTo(0.2, 12);
    expect(blended[LETTER_CLASSES.indexOf('B')]).toBeCloseTo(0.12, 12);
    expect(blended[LETTER_CLASSES.indexOf('C')]).toBeCloseTo(0.68, 12);
    expect(blended.reduce((total, value) => total + value, 0)).toBeCloseTo(1, 12);
  });

  it('can promote a letter that was not the model top choice', () => {
    const probs = probabilities({ A: 0.8, B: 0.1, C: 0.1 });
    const blended = blendPersonalSamples(probs, zeroFeatures(), [sampleAt('B', 0.1)]);
    expect(blended[LETTER_CLASSES.indexOf('A')]).toBeCloseTo(0.32, 12);
    expect(blended[LETTER_CLASSES.indexOf('B')]).toBeCloseTo(0.64, 12);
  });

  it('uses the nearest sample only', () => {
    const probs = probabilities({ A: 0.8, B: 0.2 });
    const blended = blendPersonalSamples(probs, zeroFeatures(), [
      sampleAt('A', 0.2),
      sampleAt('B', 0.4),
    ]);
    // A is nearest: A = 0.8*0.4 + 0.6 = 0.92, B stays 0.08.
    expect(blended[LETTER_CLASSES.indexOf('A')]).toBeCloseTo(0.92, 12);
    expect(blended[LETTER_CLASSES.indexOf('B')]).toBeCloseTo(0.08, 12);
  });

  it('does not blend at or beyond the 0.45 distance limit', () => {
    const probs = probabilities({ A: 0.8, B: 0.2 });
    const atLimit = blendPersonalSamples(probs, zeroFeatures(), [
      sampleAt('B', PERSONAL_DISTANCE_LIMIT),
    ]);
    const beyond = blendPersonalSamples(probs, zeroFeatures(), [
      sampleAt('B', PERSONAL_DISTANCE_LIMIT + 0.01),
    ]);
    expect(atLimit).toEqual(probs);
    expect(beyond).toEqual(probs);

    const inside = blendPersonalSamples(probs, zeroFeatures(), [
      sampleAt('B', PERSONAL_DISTANCE_LIMIT - 0.01),
    ]);
    expect(inside[LETTER_CLASSES.indexOf('B')]).toBeCloseTo(0.2 * 0.4 + 0.6, 12);
  });

  it('does not mutate probabilities, features or samples', () => {
    const probs = probabilities({ A: 0.8, B: 0.2 });
    const features = zeroFeatures();
    const sample = sampleAt('B', 0.1);
    const probsBefore = [...probs];
    const featuresBefore = [...features];
    const sampleBefore = [...sample.features];

    const blended = blendPersonalSamples(probs, features, [sample]);
    expect(probs).toEqual(probsBefore);
    expect(features).toEqual(featuresBefore);
    expect(sample.features).toEqual(sampleBefore);
    expect(blended).not.toBe(probs);

    blended[0] = 99;
    expect(probs[0]).toBe(probsBefore[0]);
  });

  it('rejects invalid probabilities and features', () => {
    expect(() => blendPersonalSamples(new Array<number>(23).fill(0), zeroFeatures(), [])).toThrow(
      /probabilities must have 24 values; received 23/,
    );
    expect(() =>
      blendPersonalSamples(
        [Number.NaN, ...new Array<number>(23).fill(0)],
        zeroFeatures(),
        [],
      ),
    ).toThrow(/probabilities\[0\] must be finite/);
    expect(() => blendPersonalSamples(probabilities({ A: 1 }), [0, 0], [])).toThrow(
      /features must have 63 values; received 2/,
    );
  });
});

describe('personal sample validation and storage helpers', () => {
  it('validates sample objects from untrusted storage', () => {
    const good = sampleAt('Q', 0.1);
    expect(isValidPersonalSample(good)).toBe(true);
    expect(isValidPersonalSample(null)).toBe(false);
    expect(isValidPersonalSample([])).toBe(false);
    expect(isValidPersonalSample({ ...good, letter: 'J' })).toBe(false);
    expect(isValidPersonalSample({ ...good, letter: 'Z' })).toBe(false);
    expect(isValidPersonalSample({ ...good, letter: 4 })).toBe(false);
    expect(isValidPersonalSample({ ...good, features: [0] })).toBe(false);
    const nan = [...good.features];
    nan[10] = Number.NaN;
    expect(isValidPersonalSample({ letter: 'Q', features: nan })).toBe(false);
    expect(isValidPersonalSample({ letter: 'Q', features: good.features.map(String) })).toBe(false);
  });

  it('parses stored data and drops malformed entries without sharing arrays', () => {
    const valid = sampleAt('A', 0.25);
    const parsed = parsePersonalSamples([
      valid,
      null,
      { letter: 'J', features: valid.features },
      { letter: 'B', features: [1, 2] },
      { letter: 'C', features: 'nope' },
      sampleAt('B', 0.5),
    ]);
    expect(parsed.map((sample) => sample.letter)).toEqual(['A', 'B']);
    expect(parsed[0]?.features).toEqual(valid.features);
    expect(parsed[0]?.features).not.toBe(valid.features);
    expect(parsePersonalSamples(null)).toEqual([]);
    expect(parsePersonalSamples({})).toEqual([]);
    expect(parsePersonalSamples('[]')).toEqual([]);
  });

  it('replaces only one letter and preserves other letters in order', () => {
    const samples = [
      sampleAt('A', 0.1),
      sampleAt('B', 0.2),
      sampleAt('A', 0.3),
      sampleAt('C', 0.4),
    ];
    const batch = [sampleAt('A', 0.5), sampleAt('A', 0.6)];
    const next = replaceLetterSamples(samples, 'A', batch);
    expect(next.map((sample) => sample.letter)).toEqual(['B', 'C', 'A', 'A']);
    expect(next.map((sample) => sample.features[0])).toEqual([0.2, 0.4, 0.5, 0.6]);
    expect(samples).toHaveLength(4);

    const relabelled = replaceLetterSamples([], 'D', [sampleAt('A', 0.7)]);
    expect(relabelled[0]?.letter).toBe('D');
    expect(relabelled[0]?.features).not.toBe(batch[0]?.features);
  });

  it('rejects bad letters or feature vectors when replacing', () => {
    expect(() => replaceLetterSamples([], 'J', [])).toThrow(
      /letter must be one of the 24 classes; received J/,
    );
    expect(() =>
      replaceLetterSamples([], 'A', [{ letter: 'A', features: [1, 2] }]),
    ).toThrow(/features must have 63 values; received 2/);
  });

  it('lists sorted unique taught letters', () => {
    expect(taughtLetters([])).toEqual([]);
    expect(
      taughtLetters([
        sampleAt('C', 0.1),
        sampleAt('A', 0.1),
        sampleAt('C', 0.2),
        sampleAt('B', 0.3),
      ]),
    ).toEqual(['A', 'B', 'C']);
  });
});
