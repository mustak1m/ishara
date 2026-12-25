import { describe, expect, it } from 'vitest';
import { predict } from '../src/recognition/mlp';
import type { LetterModel } from '../src/recognition/types';

describe('predict', () => {
  it('applies weights, biases, ReLU and softmax in order', () => {
    const model: LetterModel = {
      classes: ['FIRST', 'SECOND'],
      weights: [
        [
          [1, 0],
          [0, 1],
        ],
        [
          [1, 0],
          [0, 1],
        ],
      ],
      biases: [
        [0.25, 0],
        [0, 0],
      ],
    };

    const proba = predict(model, Float32Array.from([0.5, -0.5]));

    // Layer 0: [0.25 + 0.5, 0 - 0.5] = [0.75, -0.5] -> ReLU [0.75, 0].
    // Layer 1: [0.75, 0] -> softmax.
    expect(proba).toHaveLength(2);
    const high = 1 / (1 + Math.exp(-0.75));
    expect(proba[0]).toBeCloseTo(high, 6);
    expect(proba[1]).toBeCloseTo(1 - high, 6);
    expect((proba[0] ?? 0) + (proba[1] ?? 0)).toBeCloseTo(1, 12);
  });

  it('subtracts the maximum logit so large values stay finite', () => {
    const model: LetterModel = {
      classes: ['LOW', 'HIGH'],
      weights: [[[1]], [[1000, 1000]]],
      biases: [[0], [0, Math.log(2)]],
    };

    const proba = predict(model, Float32Array.from([1]));

    expect(proba.every(Number.isFinite)).toBe(true);
    expect(proba[0]).toBeCloseTo(1 / 3, 6);
    expect(proba[1]).toBeCloseTo(2 / 3, 6);
  });

  it('rejects mismatched features and malformed models', () => {
    const model: LetterModel = {
      classes: ['A', 'B'],
      weights: [
        [
          [1, 0],
          [0, 1],
        ],
        [
          [1, 0],
          [0, 1],
        ],
      ],
      biases: [
        [0, 0],
        [0, 0],
      ],
    };

    expect(() => predict(model, Float32Array.from([0.1, 0.2, 0.3]))).toThrow(
      /layer 0 expects 2 inputs; received 3/,
    );
    expect(() => predict(model, Float32Array.from([0.1, Number.NaN]))).toThrow(
      /features\[1\] must be finite/,
    );
    expect(() =>
      predict({ ...model, biases: [[0, 0]] }, Float32Array.from([0.1, 0.2])),
    ).toThrow(/1 bias vectors/);
    expect(() =>
      predict(
        {
          ...model,
          weights: [
            [[1], [0]],
            [
              [1, 0],
              [0, 1],
            ],
          ],
        },
        Float32Array.from([0.1, 0.2]),
      ),
    ).toThrow(/weights\[0\]\[0\] must have 2 values; received 1/);
    expect(() =>
      predict({ ...model, biases: [[0, 0], []] }, Float32Array.from([0.1, 0.2])),
    ).toThrow(/biases\[1\] is empty/);
  });
});
