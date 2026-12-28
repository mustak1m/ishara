import { SIGN_CHANNELS } from './signFeatures';
import {
  WORD_FEATURE_COUNT,
  WORD_FRAME_LENGTH,
  WORD_SEQ,
} from './wordTypes';

export const WORD_MODEL_INPUT_NAME = 'features';
export const WORD_MODEL_OUTPUT_NAME = 'logits';

export type WordWorkerInitRequest = {
  type: 'init';
  /** Set when extra words are enabled: extra words on top of v3. */
  addonUrl?: string;
  version: 'v2' | 'v3';
  modelUrl: string;
  wasmMjsUrl: string;
  wasmUrl: string;
  expectedClasses: number;
};

export type WordWorkerInferRequest = {
  type: 'infer';
  id: number;
  features: Float32Array;
};

export type WordWorkerRequest = WordWorkerInitRequest | WordWorkerInferRequest;

export type WordWorkerReadyResponse = {
  type: 'ready';
  /** Extra words from addon.json (empty when no addon is loaded). */
  extraWords: string[];
};

export type WordWorkerInitErrorResponse = {
  type: 'init-error';
  message: string;
};

export type WordWorkerResultResponse = {
  type: 'result';
  id: number;
  probabilities: number[];
  inferenceMs: number;
  features?: Float32Array;
};

export type WordWorkerInferErrorResponse = {
  type: 'error';
  id: number;
  message: string;
};

export type WordWorkerResponse =
  | WordWorkerReadyResponse
  | WordWorkerInitErrorResponse
  | WordWorkerResultResponse
  | WordWorkerInferErrorResponse;

/** Validate the 32 x 198 finite input tensor before sending it to ONNX. */
export function validateWordFeatures(features: Float32Array, version: 'v2' | 'v3' = 'v2'): void {
  const expected = WORD_SEQ * WORD_FEATURE_COUNT;
  // v3 takes any number of frames; v2 takes exactly 32.
  const wrong =
    version === 'v3'
      ? features.length === 0 || features.length % SIGN_CHANNELS !== 0
      : features.length !== expected;
  if (wrong) {
    throw new Error(
      `word features must have ${expected} values; received ${features.length}`,
    );
  }
  for (let i = 0; i < features.length; i++) {
    if (!Number.isFinite(features[i])) {
      throw new Error(`word features[${i}] must be finite`);
    }
  }
}

/** Numerically stable softmax over the model's raw logits. */
export function softmaxLogits(
  logits: ArrayLike<number>,
  expectedCount?: number,
): number[] {
  if (logits.length === 0) {
    throw new Error('word logits must not be empty');
  }
  if (expectedCount !== undefined && logits.length !== expectedCount) {
    throw new Error(
      `word model produced ${logits.length} logits; expected ${expectedCount}`,
    );
  }

  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const value = logits[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new Error(`word logits[${i}] must be finite`);
    }
    if (value > max) max = value;
  }

  const probabilities = new Array<number>(logits.length);
  let total = 0;
  for (let i = 0; i < logits.length; i++) {
    const exp = Math.exp((logits[i] ?? 0) - max);
    probabilities[i] = exp;
    total += exp;
  }
  if (!(total > 0) || !Number.isFinite(total)) {
    throw new Error('word softmax normaliser must be positive and finite');
  }
  return probabilities.map((value) => value / total);
}

/** Reject malformed ONNX feature frames copied from any external source. */
export function assertFeatureShape(value: Float32Array): void {
  if (value.length !== WORD_FRAME_LENGTH) {
    throw new Error(
      `word frame must have ${WORD_FRAME_LENGTH} values; received ${value.length}`,
    );
  }
}
