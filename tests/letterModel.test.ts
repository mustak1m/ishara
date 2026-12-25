import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { resolveAssetUrl } from '../src/assetUrl';
import {
  LETTER_MODEL_PATH,
  parseLetterModelPayload,
} from '../src/features/sign-to-text/useLetterModel';
import { LETTER_CLASSES } from '../src/recognition/types';

const ROOT = fileURLToPath(new URL('..', import.meta.url));

describe('letter model asset loading', () => {
  it('builds the model URL from the Vite base URL for root and sub-path deploys', () => {
    expect(LETTER_MODEL_PATH).toBe('models/letters/v1/model.json');
    expect(resolveAssetUrl(LETTER_MODEL_PATH, '/')).toBe(
      '/models/letters/v1/model.json',
    );
    expect(resolveAssetUrl(LETTER_MODEL_PATH, '/Ishara/')).toBe(
      '/Ishara/models/letters/v1/model.json',
    );
    expect(resolveAssetUrl(LETTER_MODEL_PATH, '/Ishara')).toBe(
      '/Ishara/models/letters/v1/model.json',
    );
    expect(resolveAssetUrl(LETTER_MODEL_PATH, './')).toBe(
      './models/letters/v1/model.json',
    );
    expect(resolveAssetUrl('/models/letters/v1/model.json', '/Ishara/')).toBe(
      '/Ishara/models/letters/v1/model.json',
    );
    expect(resolveAssetUrl(LETTER_MODEL_PATH, '')).toBe(
      '/models/letters/v1/model.json',
    );
    expect(resolveAssetUrl(LETTER_MODEL_PATH)).toBe(
      '/models/letters/v1/model.json',
    );
  });

  it('parses and validates the shipped model JSON', () => {
    const raw: unknown = JSON.parse(
      readFileSync(resolve(ROOT, 'public/models/letters/v1/model.json'), 'utf8'),
    );
    const model = parseLetterModelPayload(raw);

    expect(model.classes).toEqual([...LETTER_CLASSES]);
    expect(model.weights.map((matrix) => [matrix.length, matrix[0]?.length])).toEqual([
      [63, 256],
      [256, 128],
      [128, 24],
    ]);
    expect(model.biases.map((bias) => bias.length)).toEqual([256, 128, 24]);
  });

  it('turns shape validation failures into a clear invalid-file error', () => {
    expect(() => parseLetterModelPayload({ classes: [], weights: [], biases: [] })).toThrow(
      /The letter model file is invalid: classes must contain 24 letters; received 0/,
    );
    expect(() => parseLetterModelPayload(null)).toThrow(
      /The letter model file is invalid: model must be an object/,
    );
  });
});
