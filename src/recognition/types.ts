/** Shared types and validation for the frozen 24-letter model (v1). */

/** One MediaPipe hand landmark in normalised image coordinates. */
export type Landmark = { x: number; y: number; z: number };

/** Shape of public/models/letters/v1/model.json. */
export type LetterModel = {
  classes: string[];
  weights: number[][][];
  biases: number[][];
};

export const HAND_POINT_COUNT = 21;
export const FEATURE_COUNT = HAND_POINT_COUNT * 3;

/**
 * Frozen v1 class order: A–Y without J (so J and Z are absent).
 * Do not change this without a new model version.
 */
export const LETTER_CLASSES: readonly string[] = [
  'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y',
];

/** Documented layer shapes for v1: weights [inputs][outputs], then bias length. */
const MODEL_SHAPES: ReadonlyArray<readonly [inputs: number, outputs: number]> = [
  [FEATURE_COUNT, 256],
  [256, 128],
  [128, LETTER_CLASSES.length],
];

/** Thrown when a loaded model JSON does not match the v1 contract. */
export class ModelValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelValidationError';
  }
}

function readNumberVector(value: unknown, path: string): number[] {
  if (!Array.isArray(value)) {
    throw new ModelValidationError(`${path} must be an array of numbers`);
  }
  const vector: number[] = [];
  for (let i = 0; i < value.length; i++) {
    const entry: unknown = value[i];
    if (typeof entry !== 'number' || !Number.isFinite(entry)) {
      throw new ModelValidationError(`${path}[${i}] must be a finite number`);
    }
    vector.push(entry);
  }
  return vector;
}

function readNumberMatrix(value: unknown, path: string): number[][] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new ModelValidationError(`${path} must be a non-empty array of rows`);
  }
  const matrix: number[][] = [];
  let width = -1;
  for (let i = 0; i < value.length; i++) {
    const rowValue: unknown = value[i];
    if (!Array.isArray(rowValue) || rowValue.length === 0) {
      throw new ModelValidationError(`${path}[${i}] must be a non-empty array of numbers`);
    }
    if (width === -1) {
      width = rowValue.length;
    } else if (rowValue.length !== width) {
      throw new ModelValidationError(`${path}[${i}] has ${rowValue.length} values; expected ${width}`);
    }
    const row: number[] = [];
    for (let j = 0; j < rowValue.length; j++) {
      const entry: unknown = rowValue[j];
      if (typeof entry !== 'number' || !Number.isFinite(entry)) {
        throw new ModelValidationError(`${path}[${i}][${j}] must be a finite number`);
      }
      row.push(entry);
    }
    matrix.push(row);
  }
  return matrix;
}

/**
 * Validate parsed JSON against the frozen v1 model contract.
 * Throws ModelValidationError with a specific path for any mismatch.
 */
export function parseLetterModel(value: unknown): LetterModel {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new ModelValidationError('model must be an object with classes, weights and biases');
  }
  const record = value as Record<string, unknown>;

  const rawClasses = record['classes'];
  if (!Array.isArray(rawClasses)) {
    throw new ModelValidationError(`classes must be an array of ${LETTER_CLASSES.length} letters`);
  }
  if (rawClasses.length !== LETTER_CLASSES.length) {
    throw new ModelValidationError(
      `classes must contain ${LETTER_CLASSES.length} letters; received ${rawClasses.length}`,
    );
  }
  const classes: string[] = [];
  for (let i = 0; i < LETTER_CLASSES.length; i++) {
    const expected = LETTER_CLASSES[i];
    const actual: unknown = rawClasses[i];
    if (typeof actual !== 'string' || actual !== expected) {
      throw new ModelValidationError(
        `classes[${i}] must be ${JSON.stringify(expected)}; received ${JSON.stringify(actual) ?? String(actual)}`,
      );
    }
    classes.push(actual);
  }

  const rawWeights = record['weights'];
  const rawBiases = record['biases'];
  if (!Array.isArray(rawWeights) || rawWeights.length !== MODEL_SHAPES.length) {
    throw new ModelValidationError(`weights must be an array of ${MODEL_SHAPES.length} layer matrices`);
  }
  if (!Array.isArray(rawBiases) || rawBiases.length !== MODEL_SHAPES.length) {
    throw new ModelValidationError(`biases must be an array of ${MODEL_SHAPES.length} layer vectors`);
  }

  const weights: number[][][] = [];
  const biases: number[][] = [];

  for (let layer = 0; layer < MODEL_SHAPES.length; layer++) {
    const shape = MODEL_SHAPES[layer];
    if (shape === undefined) {
      throw new ModelValidationError(`missing documented shape for layer ${layer}`);
    }
    const [inputs, outputs] = shape;

    const matrix = readNumberMatrix(rawWeights[layer], `weights[${layer}]`);
    if (matrix.length !== inputs) {
      throw new ModelValidationError(
        `weights[${layer}] must have ${inputs} rows; received ${matrix.length}`,
      );
    }
    const columns = matrix[0]?.length ?? 0;
    if (columns !== outputs) {
      throw new ModelValidationError(
        `weights[${layer}] must have ${outputs} columns; received ${columns}`,
      );
    }
    weights.push(matrix);

    const bias = readNumberVector(rawBiases[layer], `biases[${layer}]`);
    if (bias.length !== outputs) {
      throw new ModelValidationError(
        `biases[${layer}] must have ${outputs} values; received ${bias.length}`,
      );
    }
    biases.push(bias);
  }

  return { classes, weights, biases };
}
