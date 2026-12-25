import type { LetterModel } from './types';

/**
 * Forward pass of the frozen MLP: 63 -> 256 (ReLU) -> 128 (ReLU) -> 24 (softmax).
 *
 * Uses the same plain-number maths as legacy/ishara.html: for each layer,
 * output[j] = bias[j] + sum_i input[i] * weights[layer][i][j], ReLU on every
 * layer except the last, then a numerically stable softmax.
 *
 * Returns probabilities in model.classes order. Throws on inconsistent
 * features or model shapes. Full JSON validation belongs to parseLetterModel.
 */
export function predict(model: LetterModel, features: Float32Array): number[] {
  for (let i = 0; i < features.length; i++) {
    const value = features[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new Error(`features[${i}] must be finite`);
    }
  }

  const { weights, biases } = model;
  const layerCount = weights.length;
  if (layerCount === 0 || biases.length !== layerCount) {
    throw new Error(
      `model has ${layerCount} weight matrices and ${biases.length} bias vectors`,
    );
  }

  let activations: number[] = Array.from(features);

  for (let layer = 0; layer < layerCount; layer++) {
    const matrix = weights[layer];
    const bias = biases[layer];
    if (!matrix || !bias) {
      throw new Error(`model layer ${layer} is missing weights or biases`);
    }
    if (matrix.length !== activations.length) {
      throw new Error(
        `layer ${layer} expects ${matrix.length} inputs; received ${activations.length}`,
      );
    }
    const outputWidth = bias.length;
    if (outputWidth === 0) {
      throw new Error(`biases[${layer}] is empty`);
    }

    const output = bias.slice();
    for (let i = 0; i < matrix.length; i++) {
      const row = matrix[i];
      if (!Array.isArray(row) || row.length !== outputWidth) {
        const received = Array.isArray(row) ? row.length : 'no';
        throw new Error(
          `weights[${layer}][${i}] must have ${outputWidth} values; received ${received}`,
        );
      }
      const value = activations[i];
      if (value === undefined || value === 0) continue;
      for (let j = 0; j < outputWidth; j++) {
        output[j] += value * (row[j] ?? 0);
      }
    }

    if (layer === layerCount - 1) {
      let max = -Infinity;
      for (const value of output) {
        if (value > max) max = value;
      }
      let sum = 0;
      for (let j = 0; j < outputWidth; j++) {
        const exponent = Math.exp(output[j] - max);
        output[j] = exponent;
        sum += exponent;
      }
      if (!Number.isFinite(sum) || sum <= 0) {
        throw new Error('softmax produced a non-finite sum');
      }
      for (let j = 0; j < outputWidth; j++) {
        output[j] /= sum;
      }
    } else {
      for (let j = 0; j < outputWidth; j++) {
        if (output[j] < 0) output[j] = 0;
      }
    }

    activations = output;
  }

  return activations;
}
