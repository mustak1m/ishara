import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { resolveAssetUrl } from '../src/assetUrl';
import {
  WORD_MODEL_MANIFEST_PATH,
  WORD_MODEL_WEIGHTS_PATH,
} from '../src/features/sign-to-text/useWordModel';
import {
  loadWordModel,
  parseWordModelManifest,
  predictWord,
} from '../src/recognition/wordModel';
import {
  WORD_CLASSES,
  WORD_FEATURE_COUNT,
  WORD_SEQ,
  WordModelValidationError,
} from '../src/recognition/wordTypes';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const MANIFEST_PATH = 'public/models/words/v1/model.json';
const WEIGHTS_PATH = 'public/models/words/v1/weights.bin';
const FIXTURES_PATH = 'tests/word-fixtures.json';

type WordFixtureCase = {
  name: string;
  frames: Array<Array<[number | null, number | null]>>;
  features: number[];
  proba: number[];
};

type WordFixtures = {
  meta: {
    generator: string;
    seed: number;
    tolerance: number;
    featureTolerance: number;
    cases: number;
    seq: number;
    aspect: number;
    posePoints: number[];
  };
  classes: string[];
  cases: WordFixtureCase[];
};

const manifestRaw: unknown = JSON.parse(
  readFileSync(resolve(ROOT, MANIFEST_PATH), 'utf8'),
);
const weights = readFileSync(resolve(ROOT, WEIGHTS_PATH));
const weightsBuffer = weights.buffer.slice(
  weights.byteOffset,
  weights.byteOffset + weights.byteLength,
) as ArrayBuffer;
const fixtures = JSON.parse(
  readFileSync(resolve(ROOT, FIXTURES_PATH), 'utf8'),
) as WordFixtures;

describe('word model artifacts and manifest', () => {
  it('builds manifest and weights URLs from the Vite base URL', () => {
    expect(WORD_MODEL_MANIFEST_PATH).toBe('models/words/v1/model.json');
    expect(WORD_MODEL_WEIGHTS_PATH).toBe('models/words/v1/weights.bin');
    expect(resolveAssetUrl(WORD_MODEL_MANIFEST_PATH, '/')).toBe(
      '/models/words/v1/model.json',
    );
    expect(resolveAssetUrl(WORD_MODEL_WEIGHTS_PATH, '/Ishara/')).toBe(
      '/Ishara/models/words/v1/weights.bin',
    );
    expect(resolveAssetUrl(WORD_MODEL_WEIGHTS_PATH, '/Ishara')).toBe(
      '/Ishara/models/words/v1/weights.bin',
    );
  });

  it('validates the shipped manifest and class order', () => {
    const manifest = parseWordModelManifest(manifestRaw);
    expect(manifest.classes).toEqual([...WORD_CLASSES]);
    expect(manifest.seq).toBe(WORD_SEQ);
    expect(manifest.aspect).toBe(0.75);
    expect(manifest.featureCount).toBe(WORD_FEATURE_COUNT);
    expect(manifest.sizeBytes).toBe(weights.length);
    expect(fixtures.classes).toEqual([...WORD_CLASSES]);

    const model = loadWordModel(manifest, weightsBuffer);
    expect(model.classes).toEqual([...WORD_CLASSES]);
    expect(model.foldedConvs).toHaveLength(2);
  });

  it('rejects malformed manifests and wrong weight sizes', () => {
    const valid = manifestRaw as Record<string, unknown>;
    expect(() => parseWordModelManifest(null)).toThrow(WordModelValidationError);
    expect(() =>
      parseWordModelManifest({ ...valid, classes: [...WORD_CLASSES].slice(0, 19) }),
    ).toThrow(/classes must contain 20 words/);
    expect(() =>
      parseWordModelManifest({
        ...valid,
        classes: ['hello', ...WORD_CLASSES.slice(1, 19), 'yes'],
      }),
    ).toThrow(/classes\[19\] must be "bye"/);
    expect(() => parseWordModelManifest({ ...valid, seq: 16 })).toThrow(
      /seq must be 32/,
    );
    expect(() => parseWordModelManifest({ ...valid, aspect: 1 })).toThrow(
      /aspect must be 0.75/,
    );
    expect(() =>
      parseWordModelManifest({ ...valid, posePoints: [0, 11, 12, 13, 14, 15] }),
    ).toThrow(/posePoints must be/);
    expect(() => parseWordModelManifest({ ...valid, featureCount: 197 })).toThrow(
      /featureCount must be 198/,
    );

    const manifest = parseWordModelManifest(valid);
    expect(() => loadWordModel(manifest, weightsBuffer.slice(4))).toThrow(
      /weights file is/,
    );

    const nanBytes = new Uint8Array(weightsBuffer.slice(0));
    new DataView(nanBytes.buffer).setFloat32(
      manifest.tensors['stem.bias']!.offset * 4,
      Number.NaN,
      true,
    );
    expect(() =>
      loadWordModel(manifest, nanBytes.buffer as ArrayBuffer),
    ).toThrow(/tensors\.stem\.bias\[0\] must be a finite number/);
  });

  it('rejects wrong tensor shapes and out-of-range offsets', () => {
    const duplicate = JSON.parse(JSON.stringify(manifestRaw)) as {
      tensors: Record<string, { shape: number[]; offset: number; count: number }>;
    };
    const pos = duplicate.tensors['pos'];
    if (!pos) throw new Error('test setup: missing pos tensor');
    pos.shape = [1, 16, 192];
    pos.count = 16 * 192;
    expect(() => parseWordModelManifest(duplicate)).toThrow(
      /tensors\.pos\.shape must be/,
    );

    const outOfRange = JSON.parse(JSON.stringify(manifestRaw)) as {
      tensors: Record<string, { shape: number[]; offset: number; count: number }>;
    };
    const stem = outOfRange.tensors['stem.weight'];
    if (!stem) throw new Error('test setup: missing stem tensor');
    stem.offset = 4_000_000;
    expect(() => parseWordModelManifest(outOfRange)).toThrow(
      /extends past the weights file/,
    );
  });
});

describe('word model forward pass parity (PyTorch fixtures)', () => {
  it('matches PyTorch probabilities within 0.001 for every seeded case', () => {
    const model = loadWordModel(
      parseWordModelManifest(manifestRaw),
      weightsBuffer,
    );
    expect(fixtures.meta.generator).toBe('ml/words/make_word_fixtures.py');
    expect(fixtures.cases).toHaveLength(fixtures.meta.cases);

    let worstDifference = 0;
    for (const fixture of fixtures.cases) {
      expect(fixture.features).toHaveLength(WORD_SEQ * WORD_FEATURE_COUNT);
      const probabilities = predictWord(
        model,
        Float32Array.from(fixture.features),
      );
      expect(probabilities).toHaveLength(WORD_CLASSES.length);
      expect(probabilities.reduce((sum, value) => sum + value, 0)).toBeCloseTo(
        1,
        6,
      );
      for (let i = 0; i < WORD_CLASSES.length; i++) {
        const difference = Math.abs(
          (probabilities[i] ?? 0) - (fixture.proba[i] ?? 0),
        );
        worstDifference = Math.max(worstDifference, difference);
        expect(
          difference,
          `${fixture.name} class ${WORD_CLASSES[i] ?? i}`,
        ).toBeLessThan(0.001);
      }
    }
    expect(worstDifference).toBeLessThan(0.001);
  });

  it('rejects bad input feature vectors', () => {
    const model = loadWordModel(
      parseWordModelManifest(manifestRaw),
      weightsBuffer,
    );
    expect(() => predictWord(model, new Float32Array(10))).toThrow(
      /word features must have/,
    );
    const bad = new Float32Array(WORD_SEQ * WORD_FEATURE_COUNT);
    bad[5] = Number.NaN;
    expect(() => predictWord(model, bad)).toThrow(
      /word features\[5\] must be finite/,
    );
  });
});
