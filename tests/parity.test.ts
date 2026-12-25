import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { predict } from '../src/recognition/mlp';
import { normalise } from '../src/recognition/normalise';
import {
  FEATURE_COUNT,
  LETTER_CLASSES,
  parseLetterModel,
  type Landmark,
} from '../src/recognition/types';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const readJson = (relativePath: string): unknown =>
  JSON.parse(readFileSync(resolve(ROOT, relativePath), 'utf8'));

type FixtureCase = {
  raw: number[][];
  aspect: number;
  features: number[];
  proba: number[];
};

type Fixtures = {
  meta: { tolerance: number; sklearnVersion: string };
  classes: string[];
  cases: FixtureCase[];
};

const model = parseLetterModel(readJson('public/models/letters/v1/model.json'));
const fixtures = readJson('tests/fixtures.json') as Fixtures;
const tolerance = fixtures.meta.tolerance;

/** Python normalise runs in float32; JavaScript computes in float64 then stores float32. */
const FEATURE_TOLERANCE = 1e-5;

function toLandmarks(raw: number[][]): Landmark[] {
  return raw.map((point) => ({
    x: point[0] ?? 0,
    y: point[1] ?? 0,
    z: point[2] ?? 0,
  }));
}

describe('v1 model parity with Python fixtures', () => {
  it('keeps the frozen class order and tolerance', () => {
    expect(model.classes).toEqual([...LETTER_CLASSES]);
    expect(fixtures.classes).toEqual(model.classes);
    expect(fixtures.meta.sklearnVersion).toBe('1.6.1');
    expect(tolerance).toBe(0.001);
    expect(fixtures.cases).toHaveLength(30);
  });

  it('normalise matches Python features for every fixture', () => {
    let worst = 0;
    for (const fixture of fixtures.cases) {
      const features = normalise(toLandmarks(fixture.raw), fixture.aspect);
      expect(features, `normalise returned null at aspect ${fixture.aspect}`).not.toBeNull();
      if (features === null) continue;
      expect(features).toHaveLength(FEATURE_COUNT);
      expect(fixture.features).toHaveLength(FEATURE_COUNT);

      for (let i = 0; i < FEATURE_COUNT; i++) {
        const expected = fixture.features[i] ?? Number.NaN;
        const diff = Math.abs(features[i] - expected);
        if (!(diff <= FEATURE_TOLERANCE)) {
          throw new Error(`feature ${i} differs by ${diff} at aspect ${fixture.aspect}`);
        }
        if (diff > worst) worst = diff;
      }
    }
    expect(worst).toBeLessThanOrEqual(FEATURE_TOLERANCE);
  });

  it('predict matches joblib probabilities when given the fixture features', () => {
    let worst = 0;
    for (const fixture of fixtures.cases) {
      const proba = predict(model, Float32Array.from(fixture.features));
      expect(proba).toHaveLength(LETTER_CLASSES.length);
      expect(Math.abs(proba.reduce((sum, p) => sum + p, 0) - 1)).toBeLessThan(1e-9);

      for (let i = 0; i < proba.length; i++) {
        const actual = proba[i] ?? Number.NaN;
        const expected = fixture.proba[i] ?? Number.NaN;
        expect(actual).toBeGreaterThanOrEqual(0);
        expect(actual).toBeLessThanOrEqual(1);
        const diff = Math.abs(actual - expected);
        if (!(diff <= tolerance)) {
          throw new Error(
            `probability ${i} differs by ${diff} from joblib (tolerance ${tolerance})`,
          );
        }
        if (diff > worst) worst = diff;
      }
    }
    expect(worst).toBeLessThanOrEqual(tolerance);
  });

  it('end-to-end normalise + predict matches joblib for every fixture', () => {
    let worst = 0;
    for (const fixture of fixtures.cases) {
      const features = normalise(toLandmarks(fixture.raw), fixture.aspect);
      expect(features).not.toBeNull();
      if (features === null) continue;

      const proba = predict(model, features);
      expect(proba).toHaveLength(model.classes.length);
      for (let i = 0; i < proba.length; i++) {
        const actual = proba[i] ?? Number.NaN;
        const expected = fixture.proba[i] ?? Number.NaN;
        const diff = Math.abs(actual - expected);
        if (!(diff <= tolerance)) {
          throw new Error(
            `probability ${i} differs by ${diff} at aspect ${fixture.aspect} (tolerance ${tolerance})`,
          );
        }
        if (diff > worst) worst = diff;
      }
    }
    expect(worst).toBeLessThanOrEqual(tolerance);
  });
});
