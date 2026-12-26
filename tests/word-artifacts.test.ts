import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { WORD_CLASSES } from '../src/recognition/wordTypes';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const MANIFEST = 'public/models/words/v1/model.json';
const WEIGHTS = 'public/models/words/v1/weights.bin';
const FIXTURES = 'tests/word-fixtures.json';

type Manifest = {
  classes: string[];
  seq: number;
  aspect: number;
  posePoints: number[];
  featureCount: number;
  file: string;
  sha256: string;
  sizeBytes: number;
  dtype: string;
  tensors: Record<string, { shape: number[]; offset: number; count: number }>;
  architecture: { parameterCount: number };
  scores: {
    testTop1: number;
    testTop3: number;
    testRecordings: number;
    testSigners: number;
  };
  sourceArtifacts: {
    notebook: string;
    config: string;
    model: string;
    notebookSha256: string;
    configSha256: string;
    modelSha256: string;
  };
};

const bytes = (relativePath: string) => readFileSync(resolve(ROOT, relativePath));
const text = (relativePath: string) => bytes(relativePath).toString('utf8');
const sha256 = (relativePath: string) =>
  createHash('sha256').update(bytes(relativePath)).digest('hex');
const json = <T>(relativePath: string) => JSON.parse(text(relativePath)) as T;

const manifest = json<Manifest>(MANIFEST);
const config = json<{
  words: string[];
  seq: number;
  aspect: number;
  pose_points: number[];
  features: number;
  test_top1: number;
  test_top3: number;
  test_recordings: number;
  test_signers: number;
}>(manifest.sourceArtifacts.config);
const fixtures = json<{
  meta: {
    generator: string;
    seed: number;
    tolerance: number;
    featureTolerance: number;
    modelSha256: string;
    configSha256: string;
    cases: number;
    seq: number;
    aspect: number;
    posePoints: number[];
  };
  classes: string[];
  cases: Array<{ frames: unknown[]; features: number[]; proba: number[] }>;
}>(FIXTURES);

describe('frozen words model v1 artifacts', () => {
  it('matches the supplied word config and frozen class order', () => {
    expect(manifest.classes).toEqual(config.words);
    expect(manifest.classes).toEqual([...WORD_CLASSES]);
    expect(manifest.classes).toHaveLength(20);
    expect(manifest.seq).toBe(config.seq);
    expect(manifest.aspect).toBe(config.aspect);
    expect(manifest.posePoints).toEqual(config.pose_points);
    expect(manifest.featureCount).toBe(config.features);
    expect(manifest.file).toBe('weights.bin');
    expect(manifest.sizeBytes).toBe(bytes(WEIGHTS).length);
    expect(manifest.sha256).toBe(sha256(WEIGHTS));
    expect(manifest.scores.testTop1).toBe(config.test_top1);
    expect(manifest.scores.testTop3).toBe(config.test_top3);
    expect(manifest.scores.testRecordings).toBe(config.test_recordings);
    expect(manifest.scores.testSigners).toBe(config.test_signers);
  });

  it('describes every exported tensor and its binary range', () => {
    expect(manifest.dtype).toBe('float32-le');
    const totalFloats = manifest.sizeBytes / 4;
    let sumCounts = 0;
    for (const [name, spec] of Object.entries(manifest.tensors)) {
      const expectedCount = spec.shape.reduce((a, b) => a * b, 1);
      expect(spec.count, name).toBe(expectedCount);
      expect(spec.offset, name).toBeGreaterThanOrEqual(0);
      expect(spec.offset + spec.count, name).toBeLessThanOrEqual(totalFloats);
      sumCounts += spec.count;
    }
    expect(sumCounts).toBe(manifest.architecture.parameterCount);
    expect(sumCounts).toBe(1_013_204);
  });

  it('keeps the source artifacts and parity fixtures tied to the frozen model', () => {
    expect(sha256(manifest.sourceArtifacts.model)).toBe(
      manifest.sourceArtifacts.modelSha256,
    );
    expect(sha256(manifest.sourceArtifacts.config)).toBe(
      manifest.sourceArtifacts.configSha256,
    );
    expect(sha256(manifest.sourceArtifacts.notebook)).toBe(
      manifest.sourceArtifacts.notebookSha256,
    );
    expect(fixtures.meta.modelSha256).toBe(manifest.sourceArtifacts.modelSha256);
    expect(fixtures.meta.configSha256).toBe(manifest.sourceArtifacts.configSha256);
    expect(fixtures.meta.generator).toBe('ml/words/make_word_fixtures.py');
    expect(fixtures.meta.tolerance).toBe(0.001);
    expect(fixtures.classes).toEqual([...WORD_CLASSES]);
    expect(fixtures.cases).toHaveLength(fixtures.meta.cases);
    for (const fixture of fixtures.cases) {
      expect(fixture.frames.length).toBeGreaterThanOrEqual(3);
      expect(fixture.features).toHaveLength(32 * 198);
      expect(fixture.features.every(Number.isFinite)).toBe(true);
      expect(fixture.proba).toHaveLength(20);
      expect(fixture.proba.every((value) => value >= 0 && value <= 1)).toBe(true);
      expect(fixture.proba.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 5);
    }
  });
});
