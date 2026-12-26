import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { parseWordConfig } from '../src/recognition/wordTypes';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const MODEL_DIR = 'public/models/words/v2';
const MANIFEST = `${MODEL_DIR}/model.json`;
const CONFIG = `${MODEL_DIR}/words_config.json`;
const ONNX = `${MODEL_DIR}/words_model.onnx`;
const FIXTURES = 'tests/word-fixtures.json';
const ORT_DIR = 'public/ort';
const ORT_MANIFEST = `${ORT_DIR}/manifest.json`;

type HashEntry = { source: string; sha256: string; sizeBytes: number };

type V2Manifest = {
  schemaVersion: number;
  id: string;
  version: string;
  status: string;
  format: string;
  runtime: {
    package: string;
    version: string;
    backend: string;
    worker: boolean;
    inputName: string;
    outputName: string;
    inputShape: number[];
    inputDtype: string;
    outputShape: number[];
    outputDtype: string;
    postprocess: string;
  };
  classes: string[];
  seq: number;
  aspect: number;
  runtimeAspect: string;
  posePoints: number[];
  featureCount: number;
  modelFile: string;
  modelSha256: string;
  modelSizeBytes: number;
  configFile: string;
  configSha256: string;
  configSizeBytes: number;
  architecture: { parameterCount: number; classes: number };
  scores: {
    source: string;
    heldOutSigners: number;
    testRecordings: number;
    testTop1: number;
    testTop3: number;
    siteMeasured: boolean;
  };
  sourceArtifacts: {
    notebook: string;
    notebookSha256: string;
    config: string;
    configSha256: string;
    pytorchModel: string;
    pytorchModelSha256: string;
    onnxModel: string;
    onnxModelSha256: string;
  };
};

type OrtManifest = {
  schemaVersion: number;
  package: string;
  version: string;
  license: string;
  wasmBasePath: string;
  wasmFiles: Record<string, HashEntry>;
};

type WordConfigRaw = {
  words: string[];
  seq: number;
  aspect: number;
  pose_points: number[];
  features: number;
  test_top1: number;
  test_top3: number;
  test_recordings: number;
  test_signers: number;
};

const readBytes = (relativePath: string) => readFileSync(resolve(ROOT, relativePath));
const text = (relativePath: string) => readBytes(relativePath).toString('utf8');
const sha256 = (relativePath: string) =>
  createHash('sha256').update(readBytes(relativePath)).digest('hex');
const json = <T>(relativePath: string) => JSON.parse(text(relativePath)) as T;

function listFiles(directory: string): string[] {
  const files: string[] = [];
  for (const name of readdirSync(directory)) {
    const relative = `${directory}/${name}`;
    if (statSync(resolve(ROOT, relative)).isDirectory()) {
      files.push(...listFiles(relative));
    } else {
      files.push(relative);
    }
  }
  return files;
}

const manifest = json<V2Manifest>(MANIFEST);
const rawConfig = json<WordConfigRaw>(CONFIG);
const config = parseWordConfig(rawConfig);

const fixtures = json<{
  meta: {
    generator: string;
    seed: number;
    tolerance: number;
    featureTolerance: number;
    onnxruntimeVersion: string;
    modelSha256: string;
    configSha256: string;
    seq: number;
    posePoints: number[];
    trainingAspect: number;
    cases: number;
  };
  classes: string[];
  cases: Array<{
    name: string;
    aspect: number;
    frames: unknown[];
    features: number[];
    logits: number[];
    proba: number[];
  }>;
}>(FIXTURES);

describe('words model v2 artifacts', () => {
  it('matches the supplied words_config.json runtime word list', () => {
    expect(manifest.classes).toEqual(rawConfig.words);
    expect(manifest.classes).toEqual([...config.words]);
    expect(manifest.classes).toHaveLength(245);
    expect(manifest.seq).toBe(rawConfig.seq);
    expect(manifest.aspect).toBe(rawConfig.aspect);
    expect(manifest.posePoints).toEqual(rawConfig.pose_points);
    expect(manifest.featureCount).toBe(rawConfig.features);
    expect(manifest.runtimeAspect).toBe('videoWidth / videoHeight');
    expect(manifest.configFile).toBe('words_config.json');
    expect(manifest.modelFile).toBe('words_model.onnx');
  });

  it('records the ONNX model and runtime config hashes and sizes', () => {
    expect(manifest.schemaVersion).toBe(1);
    expect(manifest.id).toBe('ishara-words-v2');
    expect(manifest.version).toBe('v2');
    expect(manifest.status).toBe('active');
    expect(manifest.format).toBe('onnx');
    expect(manifest.runtime).toMatchObject({
      package: 'onnxruntime-web',
      version: '1.31.1',
      backend: 'wasm',
      worker: true,
      inputName: 'features',
      outputName: 'logits',
      inputShape: [1, 32, 198],
      inputDtype: 'float32',
      outputShape: [1, 245],
      outputDtype: 'float32',
      postprocess: 'softmax over logits',
    });
    expect(manifest.architecture.classes).toBe(245);
    expect(manifest.architecture.parameterCount).toBe(2_687_733);

    expect(manifest.modelSizeBytes).toBe(readBytes(ONNX).length);
    expect(manifest.modelSha256).toBe(sha256(ONNX));
    expect(manifest.configSizeBytes).toBe(readBytes(CONFIG).length);
    expect(manifest.configSha256).toBe(sha256(CONFIG));
  });

  it('labels supplied held-out scores as artifact figures, not site measurements', () => {
    expect(manifest.scores).toEqual({
      source:
        'supplied words_config.json held-out split; not a live measurement of this website',
      heldOutSigners: rawConfig.test_signers,
      testRecordings: rawConfig.test_recordings,
      testTop1: rawConfig.test_top1,
      testTop3: rawConfig.test_top3,
      siteMeasured: false,
    });
  });

  it('keeps supplied originals in ml/words250 tied to the shipped v2 files', () => {
    const source = manifest.sourceArtifacts;
    expect(sha256(source.notebook)).toBe(source.notebookSha256);
    expect(sha256(source.config)).toBe(source.configSha256);
    expect(sha256(source.pytorchModel)).toBe(source.pytorchModelSha256);
    expect(sha256(source.onnxModel)).toBe(source.onnxModelSha256);
    expect(source.config).toBe('ml/words250/words_config.json');
    expect(source.onnxModel).toBe('ml/words250/words_model.onnx');
    expect(source.pytorchModel).toBe('ml/words250/words_model.pt');
    expect(source.notebook).toBe('ml/words250/ishara_words250_kaggle.ipynb');

    expect(sha256(CONFIG)).toBe(sha256(source.config));
    expect(sha256(ONNX)).toBe(sha256(source.onnxModel));
  });

  it('keeps the frozen v1 artifacts untouched', () => {
    expect(sha256('public/models/words/v1/weights.bin')).toBe(
      '838c37bd30947a4d6065d76e260329b2232417aeb89ebd75476f703684332c3f',
    );
    expect(sha256('public/models/words/v1/model.json')).toBe(
      '3758984eb7e220a6aa1ed03e67701aa3f8d2ef9c6a8cf3df0eeabc6820b70a3d',
    );
  });

  it('ties parity fixtures to the v2 config, ONNX model and new feature recipe', () => {
    expect(fixtures.meta.generator).toBe('ml/words250/make_word_fixtures.py');
    expect(fixtures.meta.modelSha256).toBe(manifest.modelSha256);
    expect(fixtures.meta.configSha256).toBe(manifest.configSha256);
    expect(fixtures.meta.tolerance).toBe(0.001);
    expect(fixtures.meta.featureTolerance).toBe(1e-5);
    expect(fixtures.meta.seq).toBe(32);
    expect(fixtures.meta.posePoints).toEqual([0, 11, 12, 13, 14, 15, 16]);
    expect(fixtures.meta.trainingAspect).toBe(0.75);
    expect(fixtures.classes).toEqual(rawConfig.words);
    expect(fixtures.cases).toHaveLength(fixtures.meta.cases);
    expect(fixtures.cases).toHaveLength(4);

    const aspects = fixtures.cases.map((fixture) => fixture.aspect);
    expect(aspects).toContain(0.75);
    expect(aspects).toContain(16 / 9);
    for (const fixture of fixtures.cases) {
      expect(fixture.frames.length).toBeGreaterThanOrEqual(3);
      expect(fixture.features).toHaveLength(32 * 198);
      expect(fixture.features.every(Number.isFinite)).toBe(true);
      expect(fixture.logits).toHaveLength(245);
      expect(fixture.proba).toHaveLength(245);
      expect(fixture.proba.every((value) => value >= 0 && value <= 1)).toBe(true);
      expect(fixture.proba.reduce((sum, value) => sum + value, 0)).toBeCloseTo(
        1,
        5,
      );
    }
  });
});

describe('self-hosted ONNX Runtime Web wasm assets', () => {
  const ortManifest = json<OrtManifest>(ORT_MANIFEST);

  it('pins onnxruntime-web 1.31.1 and only ships the required wasm runtime files', () => {
    expect(ortManifest.schemaVersion).toBe(1);
    expect(ortManifest.package).toBe('onnxruntime-web');
    expect(ortManifest.version).toBe('1.31.1');
    expect(ortManifest.license).toBe('MIT');
    expect(ortManifest.wasmBasePath).toBe('ort/');
    expect(Object.keys(ortManifest.wasmFiles).sort()).toEqual([
      'ort-wasm-simd-threaded.mjs',
      'ort-wasm-simd-threaded.wasm',
    ]);
    for (const [relative, entry] of Object.entries(ortManifest.wasmFiles)) {
      expect(entry.source).toContain('onnxruntime-web@1.31.1/dist/');
      const path = `${ORT_DIR}/${relative}`;
      expect(sha256(path), relative).toBe(entry.sha256);
      expect(readBytes(path).length, relative).toBe(entry.sizeBytes);
    }
    expect(
      listFiles(ORT_DIR)
        .map((file) => file.replace(`${ORT_DIR}/`, ''))
        .sort(),
    ).toEqual([
      'manifest.json',
      'ort-wasm-simd-threaded.mjs',
      'ort-wasm-simd-threaded.wasm',
    ]);
  });
});
