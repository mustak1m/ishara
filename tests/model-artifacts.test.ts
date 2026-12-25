import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const MODEL_PATH = 'public/models/letters/v1/model.json';
const MANIFEST_PATH = 'public/models/letters/v1/manifest.json';
const FIXTURES_PATH = 'tests/fixtures.json';

const LETTERS = [...'ABCDEFGHIKLMNOPQRSTUVWXY'];
const ASPECTS = [4 / 3, 16 / 9, 3 / 4];

type Model = { classes: string[]; weights: number[][][]; biases: number[][] };

type Artifact = { path: string; sha256: string; sizeBytes: number };

type Manifest = {
  version: string;
  file: string;
  sha256: string;
  sizeBytes: number;
  classes: string[];
  architecture: {
    layers: number[];
    parameterCount: number;
    weightShapes: number[][];
    biasShapes: number[][];
  };
  scores: {
    unseenSigners: number | null;
    samePeopleHoldout: number | null;
    measured: boolean;
  };
  artifacts: {
    joblib: Artifact;
    notebook: Artifact;
    legacyPrototype: Artifact;
    fixtures: Artifact;
  };
};

type FixtureCase = {
  raw: number[][];
  aspect: number;
  features: number[];
  proba: number[];
};

type Fixtures = {
  meta: {
    generator: string;
    seed: number;
    tolerance: number;
    joblibSha256: string;
    sklearnVersion: string;
    casesPerAspect: number;
  };
  classes: string[];
  cases: FixtureCase[];
};

type Notebook = { cells: Array<{ outputs?: unknown[] }> };

const readBytes = (relativePath: string) => readFileSync(resolve(ROOT, relativePath));
const readText = (relativePath: string) => readBytes(relativePath).toString('utf8');
const readJson = <T>(relativePath: string) => JSON.parse(readText(relativePath)) as T;
const sha256 = (relativePath: string) =>
  createHash('sha256').update(readBytes(relativePath)).digest('hex');

const isFiniteList = (values: number[]) => values.every(Number.isFinite);

const model = readJson<Model>(MODEL_PATH);
const manifest = readJson<Manifest>(MANIFEST_PATH);
const fixtures = readJson<Fixtures>(FIXTURES_PATH);

describe('frozen letters model v1', () => {
  it('model.json has the frozen class order and documented shapes', () => {
    expect(model.classes).toEqual(LETTERS);
    expect(model.weights.map((matrix) => [matrix.length, matrix[0]?.length])).toEqual([
      [63, 256],
      [256, 128],
      [128, 24],
    ]);
    expect(model.biases.map((bias) => bias.length)).toEqual([256, 128, 24]);

    const weights = model.weights.flat(2);
    const biases = model.biases.flat();
    expect(weights).toHaveLength(63 * 256 + 256 * 128 + 128 * 24);
    expect(weights.length + biases.length).toBe(52376);
    expect(isFiniteList(weights)).toBe(true);
    expect(isFiniteList(biases)).toBe(true);
  });

  it('manifest describes the model and matches the shipped file', () => {
    expect(manifest.version).toBe('v1');
    expect(manifest.file).toBe('model.json');
    expect(manifest.classes).toEqual(LETTERS);
    expect(manifest.architecture.layers).toEqual([63, 256, 128, 24]);
    expect(manifest.architecture.weightShapes).toEqual(
      model.weights.map((matrix) => [matrix.length, matrix[0]?.length]),
    );
    expect(manifest.architecture.biasShapes).toEqual(
      model.biases.map((bias) => [bias.length]),
    );
    expect(manifest.architecture.parameterCount).toBe(
      model.weights.flat(2).length + model.biases.flat().length,
    );
    expect(manifest.sha256).toBe(sha256(MODEL_PATH));
    expect(manifest.sizeBytes).toBe(readBytes(MODEL_PATH).length);

    // No accuracy has been measured for v1; never fill these in without a test.
    expect(manifest.scores.measured).toBe(false);
    expect(manifest.scores.unseenSigners).toBeNull();
    expect(manifest.scores.samePeopleHoldout).toBeNull();
  });

  it('copied originals and fixtures match the manifest hashes', () => {
    for (const artifact of Object.values(manifest.artifacts)) {
      expect(sha256(artifact.path), artifact.path).toBe(artifact.sha256);
      expect(readBytes(artifact.path).length, artifact.path).toBe(artifact.sizeBytes);
    }

    expect(manifest.artifacts.joblib.path).toBe('ml/ishara_letters.joblib');
    expect(manifest.artifacts.notebook.path).toBe('ml/ishara_train_and_export.ipynb');
    expect(manifest.artifacts.legacyPrototype.path).toBe('legacy/ishara.html');
    expect(manifest.artifacts.fixtures.path).toBe(FIXTURES_PATH);
  });

  it('preserved originals are consistent with the shipped model', () => {
    // The legacy prototype embeds the same weights as model.json.
    const html = readText('legacy/ishara.html');
    const embedded = /const MODEL = (\{.*?\});\n/.exec(html);
    expect(embedded).not.toBeNull();
    const embeddedModel: unknown = JSON.parse(embedded?.[1] ?? 'null');
    expect(embeddedModel).toEqual(model);

    // The notebook copy really has no saved outputs (so no recorded accuracy).
    const notebook = readJson<Notebook>('ml/ishara_train_and_export.ipynb');
    expect(notebook.cells.every((cell) => (cell.outputs ?? []).length === 0)).toBe(true);

    // Fixtures were generated from the same joblib recorded in the manifest.
    expect(fixtures.meta.joblibSha256).toBe(manifest.artifacts.joblib.sha256);
  });

  it('fixtures contain 30 generated parity cases in the documented shape', () => {
    expect(fixtures.classes).toEqual(LETTERS);
    expect(fixtures.cases).toHaveLength(30);
    expect(fixtures.meta.generator).toBe('ml/make_fixtures.py');
    expect(fixtures.meta.sklearnVersion).toBe('1.6.1');
    expect(fixtures.meta.seed).toBe(0);
    expect(fixtures.meta.tolerance).toBe(0.001);

    for (const aspect of ASPECTS) {
      const matching = fixtures.cases.filter(
        (fixture) => Math.abs(fixture.aspect - aspect) < 1e-12,
      );
      expect(matching).toHaveLength(fixtures.meta.casesPerAspect);
    }

    for (const fixture of fixtures.cases) {
      expect(fixture.raw).toHaveLength(21);
      expect(
        fixture.raw.every((point) => point.length === 3 && isFiniteList(point)),
      ).toBe(true);

      expect(fixture.features).toHaveLength(63);
      expect(isFiniteList(fixture.features)).toBe(true);

      // Wrist is at the origin; at least one point sits at distance 1.
      expect(fixture.features.slice(0, 3).every((value) => Math.abs(value) < 1e-12)).toBe(true);
      const maxPointNorm = Math.max(
        ...Array.from({ length: 21 }, (_, i) =>
          Math.hypot(
            fixture.features[3 * i] ?? 0,
            fixture.features[3 * i + 1] ?? 0,
            fixture.features[3 * i + 2] ?? 0,
          ),
        ),
      );
      expect(maxPointNorm).toBeCloseTo(1, 5);

      expect(fixture.proba).toHaveLength(24);
      expect(isFiniteList(fixture.proba)).toBe(true);
      expect(fixture.proba.every((p) => p >= 0 && p <= 1)).toBe(true);
      expect(fixture.proba.reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 5);
    }
  });
});
