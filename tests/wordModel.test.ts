import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web/wasm';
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
  WORD_FRAME_LENGTH,
  prepareWordWindow,
} from '../src/recognition/wordFeatures';
import {
  WORD_MODEL_INPUT_NAME,
  WORD_MODEL_OUTPUT_NAME,
  softmaxLogits,
  validateWordFeatures,
} from '../src/recognition/wordModel';
import { WORD_FEATURE_COUNT, WORD_SEQ } from '../src/recognition/wordTypes';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const FIXTURES_PATH = 'tests/word-fixtures.json';
const CONFIG_PATH = 'public/models/words/v2/words_config.json';
const ONNX_PATH = 'public/models/words/v2/words_model.onnx';
const ORT_MJS_PATH = 'public/ort/ort-wasm-simd-threaded.mjs';
const ORT_WASM_PATH = 'public/ort/ort-wasm-simd-threaded.wasm';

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

function frameFromJson(
  json: Array<Array<[number | null, number | null]>>,
): Float32Array[] {
  return json.map((frame) => {
    const values = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    for (let point = 0; point < frame.length; point++) {
      const pair = frame[point];
      if (!pair) continue;
      if (pair[0] !== null) values[point * 2] = pair[0];
      if (pair[1] !== null) values[point * 2 + 1] = pair[1];
    }
    return values;
  });
}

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

describe('ONNX word model parity (supplied ONNX fixtures)', () => {
  it('matches ONNX probabilities within 0.001 for every fixture aspect', async () => {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = {
      mjs: pathToFileURL(resolve(ROOT, ORT_MJS_PATH)).href,
      wasm: pathToFileURL(resolve(ROOT, ORT_WASM_PATH)).href,
    };

    const modelBytes = new Uint8Array(readFileSync(resolve(ROOT, ONNX_PATH)));
    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
    });

    try {
      expect(Array.from(session.inputNames)).toEqual([WORD_MODEL_INPUT_NAME]);
      expect(Array.from(session.outputNames)).toEqual([WORD_MODEL_OUTPUT_NAME]);
      expect(fixtures.meta.generator).toBe(
        'ml/words250/make_word_fixtures.py',
      );
      expect(fixtures.classes).toEqual(
        parseWordConfigPayload(
          JSON.parse(readFileSync(resolve(ROOT, CONFIG_PATH), 'utf8')),
        ).words,
      );

      let worstDifference = 0;
      for (const fixture of fixtures.cases) {
        const frames = frameFromJson(fixture.frames);
        const prepared = prepareWordWindow(frames, fixture.aspect);
        expect(prepared, fixture.name).not.toBeNull();
        if (prepared === null) continue;

        const input = new ort.Tensor('float32', prepared, [
          1,
          WORD_SEQ,
          WORD_FEATURE_COUNT,
        ]);
        const outputs = await session.run({ [WORD_MODEL_INPUT_NAME]: input });
        const output = outputs[WORD_MODEL_OUTPUT_NAME];
        expect(output).toBeDefined();
        if (output === undefined) continue;
        expect(Array.from(output.dims)).toEqual([1, fixture.proba.length]);
        expect(output.data).toBeInstanceOf(Float32Array);

        const probabilities = softmaxLogits(
          output.data as Float32Array,
          fixture.proba.length,
        );
        for (let i = 0; i < probabilities.length; i++) {
          const difference = Math.abs(
            (probabilities[i] ?? 0) - (fixture.proba[i] ?? 0),
          );
          worstDifference = Math.max(worstDifference, difference);
          expect(
            difference,
            `${fixture.name} class ${fixtures.classes[i] ?? i}`,
          ).toBeLessThan(0.001);
        }
      }
      expect(worstDifference).toBeLessThan(0.001);
    } finally {
      await session.release();
    }
  }, 30_000);
});
