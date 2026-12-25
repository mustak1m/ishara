import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  LETTER_CLASSES,
  ModelValidationError,
  parseLetterModel,
  type LetterModel,
} from '../src/recognition/types';

const ROOT = fileURLToPath(new URL('..', import.meta.url));

const zeros = (rows: number, columns: number): number[][] =>
  Array.from({ length: rows }, () => new Array<number>(columns).fill(0));

function makeValidModel(): LetterModel {
  return {
    classes: [...LETTER_CLASSES],
    weights: [zeros(63, 256), zeros(256, 128), zeros(128, 24)],
    biases: [
      new Array<number>(256).fill(0),
      new Array<number>(128).fill(0),
      new Array<number>(24).fill(0),
    ],
  };
}

describe('parseLetterModel', () => {
  it('accepts the shipped model.json', () => {
    const raw: unknown = JSON.parse(
      readFileSync(resolve(ROOT, 'public/models/letters/v1/model.json'), 'utf8'),
    );
    const model = parseLetterModel(raw);

    expect(model.classes).toEqual([...LETTER_CLASSES]);
    expect(model.classes).toHaveLength(24);
    expect(model.weights.map((matrix) => [matrix.length, matrix[0]?.length])).toEqual([
      [63, 256],
      [256, 128],
      [128, 24],
    ]);
    expect(model.biases.map((bias) => bias.length)).toEqual([256, 128, 24]);
  });

  it('accepts a synthetic model of the documented shape', () => {
    const model = parseLetterModel(makeValidModel());
    expect(model.classes).toEqual([...LETTER_CLASSES]);
    expect(model.weights).toHaveLength(3);
    expect(model.biases).toHaveLength(3);
  });

  it('rejects values that are not model objects', () => {
    for (const raw of [null, undefined, 'model', 42, true, []]) {
      expect(() => parseLetterModel(raw)).toThrow(ModelValidationError);
      expect(() => parseLetterModel(raw)).toThrow(/must be an object/);
    }
  });

  it('rejects a bad class list', () => {
    const wrongLength = makeValidModel();
    wrongLength.classes = wrongLength.classes.slice(0, 23);
    expect(() => parseLetterModel(wrongLength)).toThrow(
      /classes must contain 24 letters; received 23/,
    );

    const wrongOrder = makeValidModel();
    wrongOrder.classes[9] = 'J';
    expect(() => parseLetterModel(wrongOrder)).toThrow(
      /classes\[9\] must be "K"; received "J"/,
    );

    const notStrings = { ...makeValidModel(), classes: [...LETTER_CLASSES.slice(0, 23), 7] };
    expect(() => parseLetterModel(notStrings)).toThrow(/classes\[23\] must be "Y"/);

    expect(() =>
      parseLetterModel({ ...makeValidModel(), classes: 'ABCDEFGHIKLMNOPQRSTUVWXY' }),
    ).toThrow(/classes must be an array of 24 letters/);
  });

  it('rejects wrong layer counts and shapes', () => {
    expect(() =>
      parseLetterModel({ ...makeValidModel(), weights: [zeros(63, 256), zeros(256, 128)] }),
    ).toThrow(/weights must be an array of 3 layer matrices/);

    expect(() =>
      parseLetterModel({ ...makeValidModel(), biases: [new Array<number>(256).fill(0)] }),
    ).toThrow(/biases must be an array of 3 layer vectors/);

    const badRows = makeValidModel();
    badRows.weights[1] = zeros(255, 128);
    expect(() => parseLetterModel(badRows)).toThrow(
      /weights\[1\] must have 256 rows; received 255/,
    );

    const badColumns = makeValidModel();
    badColumns.weights[2] = zeros(128, 25);
    expect(() => parseLetterModel(badColumns)).toThrow(
      /weights\[2\] must have 24 columns; received 25/,
    );

    const ragged = makeValidModel();
    ragged.weights[0][5] = new Array<number>(255).fill(0);
    expect(() => parseLetterModel(ragged)).toThrow(
      /weights\[0\]\[5\] has 255 values; expected 256/,
    );

    const badBias = makeValidModel();
    badBias.biases[2] = new Array<number>(23).fill(0);
    expect(() => parseLetterModel(badBias)).toThrow(
      /biases\[2\] must have 24 values; received 23/,
    );
  });

  it('rejects non-finite or non-numeric weights and biases', () => {
    const nanWeight = makeValidModel();
    nanWeight.weights[0][0][0] = Number.NaN;
    expect(() => parseLetterModel(nanWeight)).toThrow(
      /weights\[0\]\[0\]\[0\] must be a finite number/,
    );

    const infiniteBias = makeValidModel();
    infiniteBias.biases[1][3] = Number.NEGATIVE_INFINITY;
    expect(() => parseLetterModel(infiniteBias)).toThrow(
      /biases\[1\]\[3\] must be a finite number/,
    );

    const stringModel = JSON.parse(JSON.stringify(makeValidModel())) as {
      classes: unknown;
      weights: unknown[][][];
      biases: unknown[][];
    };
    const firstRow = stringModel.weights[0]?.[0];
    if (!Array.isArray(firstRow)) throw new Error('test setup: missing first weight row');
    firstRow[0] = '0.5';
    expect(() => parseLetterModel(stringModel)).toThrow(ModelValidationError);
    expect(() => parseLetterModel(stringModel)).toThrow(
      /weights\[0\]\[0\]\[0\] must be a finite number/,
    );
  });
});
