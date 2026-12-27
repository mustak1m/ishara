import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { resolveAssetUrl } from '../src/assetUrl';
import {
  WORD_CONFIG_PATH,
  WORD_MODEL_PATH,
  WORD_ORT_MJS_PATH,
  WORD_ORT_WASM_PATH,
  parseWordConfigPayload,
} from '../src/features/sign-to-text/useWordModel';
import {
} from '../src/recognition/wordFeatures';
import {
  softmaxLogits,
  validateWordFeatures,
} from '../src/recognition/wordModel';
import { WORD_FEATURE_COUNT, WORD_SEQ } from '../src/recognition/wordTypes';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const FIXTURES_PATH = 'tests/word-fixtures.json';

type FixtureCase = {
  name: string;
  aspect: number;
  frames: Array<Array<[number | null, number | null]>>;
  features: number[];
  logits: number[];
  proba: number[];
};

type WordFixtures = {
  meta: {
    generator: string;
    seed: number;
    tolerance: number;
    featureTolerance: number;
    modelSha256: string;
    configSha256: string;
    seq: number;
    posePoints: number[];
    trainingAspect: number;
    cases: number;
  };
  classes: string[];
  cases: FixtureCase[];
};

const fixtures = JSON.parse(
  readFileSync(resolve(ROOT, FIXTURES_PATH), 'utf8'),
) as WordFixtures;


describe('word model asset URLs', () => {
  it('builds runtime config, ONNX and ORT wasm URLs from the Vite base URL', () => {
    expect(WORD_CONFIG_PATH).toBe('models/words/v3/words_config.json');
    expect(WORD_MODEL_PATH).toBe('models/words/v3/words_model.onnx');
    expect(WORD_ORT_MJS_PATH).toBe('ort/ort-wasm-simd-threaded.mjs');
    expect(WORD_ORT_WASM_PATH).toBe('ort/ort-wasm-simd-threaded.wasm');
    expect(resolveAssetUrl(WORD_CONFIG_PATH, '/')).toBe(
      '/models/words/v3/words_config.json',
    );
    expect(resolveAssetUrl(WORD_MODEL_PATH, '/Ishara/')).toBe(
      '/Ishara/models/words/v3/words_model.onnx',
    );
    expect(resolveAssetUrl(WORD_ORT_MJS_PATH, '/Ishara')).toBe(
      '/Ishara/ort/ort-wasm-simd-threaded.mjs',
    );
    expect(resolveAssetUrl(WORD_ORT_WASM_PATH, '/Ishara')).toBe(
      '/Ishara/ort/ort-wasm-simd-threaded.wasm',
    );
  });

  it('reports invalid runtime config payloads clearly', () => {
    expect(() => parseWordConfigPayload({ words: [] })).toThrow(
      /The word config file is invalid: words must be a non-empty array/,
    );
  });
});

describe('softmax and feature validation', () => {
  it('matches fixture probabilities from the stored logits', () => {
    expect(fixtures.cases).toHaveLength(4);
    for (const fixture of fixtures.cases) {
      const probabilities = softmaxLogits(fixture.logits, fixture.proba.length);
      expect(probabilities).toHaveLength(fixture.proba.length);
      let worst = 0;
      for (let i = 0; i < probabilities.length; i++) {
        worst = Math.max(
          worst,
          Math.abs((probabilities[i] ?? 0) - (fixture.proba[i] ?? 0)),
        );
      }
      expect(worst, fixture.name).toBeLessThan(1e-7);
    }
  });

  it('is numerically stable and rejects malformed logits', () => {
    const probs = softmaxLogits([1000, 1000, 999]);
    expect(probs[0]).toBeCloseTo(probs[1] ?? 0, 12);
    expect(probs[0]).toBeGreaterThan(probs[2] ?? 0);
    expect(probs.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 12);
    expect(() => softmaxLogits([])).toThrow(/must not be empty/);
    expect(() => softmaxLogits([1, Number.NaN])).toThrow(
      /word logits\[1\] must be finite/,
    );
    expect(() => softmaxLogits([1, 2], 3)).toThrow(
      /word model produced 2 logits; expected 3/,
    );
  });

  it('validates 32 x 198 finite input features', () => {
    const valid = new Float32Array(WORD_SEQ * WORD_FEATURE_COUNT);
    expect(() => validateWordFeatures(valid)).not.toThrow();
    expect(() => validateWordFeatures(new Float32Array(10))).toThrow(
      /word features must have/,
    );
    const bad = new Float32Array(WORD_SEQ * WORD_FEATURE_COUNT);
    bad[5] = Number.NaN;
    expect(() => validateWordFeatures(bad)).toThrow(
      /word features\[5\] must be finite/,
    );
  });
});

