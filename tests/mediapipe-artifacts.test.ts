import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { resolveAssetUrl } from '../src/assetUrl';
import {
  DEFAULT_HAND_TRACKER_ASSETS,
  HAND_TRACKER_MODEL_PATH,
  HAND_TRACKER_WASM_PATH,
} from '../src/camera/useHandTracker';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const MEDIAPIPE = 'public/mediapipe';

type ArtifactEntry = { source: string; sha256: string; sizeBytes: number };
type MediapipeManifest = {
  schemaVersion: number;
  package: string;
  version: string;
  wasmBasePath: string;
  modelAssetPath: string;
  wasmFiles: Record<string, ArtifactEntry>;
  modelFile: ArtifactEntry & { path: string; variant: string };
};

const readBytes = (relativePath: string) => readFileSync(resolve(ROOT, relativePath));
const sha256 = (relativePath: string) =>
  createHash('sha256').update(readBytes(relativePath)).digest('hex');
const manifest = JSON.parse(
  readBytes(`${MEDIAPIPE}/manifest.json`).toString('utf8'),
) as MediapipeManifest;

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

describe('self-hosted MediaPipe assets (T7)', () => {
  it('pins @mediapipe/tasks-vision 0.10.14 and the prototype float16/1 model', () => {
    expect(manifest.schemaVersion).toBe(1);
    expect(manifest.package).toBe('@mediapipe/tasks-vision');
    expect(manifest.version).toBe('0.10.14');
    expect(manifest.modelFile.variant).toBe('float16/1');
    expect(manifest.modelFile.source).toContain(
      'mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    );
    for (const entry of Object.values(manifest.wasmFiles)) {
      expect(entry.source).toContain('@mediapipe/tasks-vision@0.10.14/wasm/');
    }
  });

  it('loads self-hosted files relative to the Vite base URL, not a CDN', () => {
    expect(HAND_TRACKER_WASM_PATH).toBe(manifest.wasmBasePath);
    expect(HAND_TRACKER_MODEL_PATH).toBe(manifest.modelAssetPath);

    const rootWasm = resolveAssetUrl(HAND_TRACKER_WASM_PATH, '/');
    const rootModel = resolveAssetUrl(HAND_TRACKER_MODEL_PATH, '/');
    expect(DEFAULT_HAND_TRACKER_ASSETS).toEqual({
      wasmBasePath: rootWasm,
      modelAssetPath: rootModel,
    });
    expect(rootWasm).toBe('/mediapipe/wasm');
    expect(rootModel).toBe('/mediapipe/hand_landmarker.task');
    expect(resolveAssetUrl(HAND_TRACKER_WASM_PATH, '/Ishara/')).toBe(
      '/Ishara/mediapipe/wasm',
    );
    expect(resolveAssetUrl(HAND_TRACKER_MODEL_PATH, '/Ishara')).toBe(
      '/Ishara/mediapipe/hand_landmarker.task',
    );
    expect(DEFAULT_HAND_TRACKER_ASSETS.wasmBasePath).not.toMatch(/^https?:/);
    expect(DEFAULT_HAND_TRACKER_ASSETS.modelAssetPath).not.toMatch(/^https?:/);
  });

  it('every shipped file matches the manifest hash and size', () => {
    const expectedWasm = Object.keys(manifest.wasmFiles).sort();
    expect(expectedWasm).toEqual([
      'wasm/vision_wasm_internal.js',
      'wasm/vision_wasm_internal.wasm',
      'wasm/vision_wasm_nosimd_internal.js',
      'wasm/vision_wasm_nosimd_internal.wasm',
    ]);

    for (const [relative, entry] of Object.entries(manifest.wasmFiles)) {
      const path = `${MEDIAPIPE}/${relative}`;
      expect(sha256(path)).toBe(entry.sha256);
      expect(readBytes(path).length).toBe(entry.sizeBytes);
    }

    const modelPath = `${MEDIAPIPE}/${manifest.modelFile.path}`;
    expect(sha256(modelPath)).toBe(manifest.modelFile.sha256);
    expect(readBytes(modelPath).length).toBe(manifest.modelFile.sizeBytes);
  });

  it('contains exactly the manifest, wasm files and model file (no .gitkeep or stray files)', () => {
    const shipped = listFiles(MEDIAPIPE)
      .map((file) => file.replace(`${MEDIAPIPE}/`, ''))
      .sort();
    const expected = [
      'hand_landmarker.task',
      'manifest.json',
      'wasm/vision_wasm_internal.js',
      'wasm/vision_wasm_internal.wasm',
      'wasm/vision_wasm_nosimd_internal.js',
      'wasm/vision_wasm_nosimd_internal.wasm',
    ];
    expect(shipped).toEqual(expected);
  });
});
