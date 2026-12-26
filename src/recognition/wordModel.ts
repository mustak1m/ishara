import {
  POSE_POINTS,
  WORD_ASPECT,
  WORD_CLASSES,
  WORD_FEATURE_COUNT,
  WORD_SEQ,
  WORD_TENSOR_SHAPES,
  WordModelValidationError,
  tensorCount,
  type WordModelManifest,
  type WordTensorSpec,
} from './wordTypes';

const MODEL_DIM = 192;
const HEAD_COUNT = 4;
const HEAD_DIM = MODEL_DIM / HEAD_COUNT;
const FF_DIM = 384;
const CONV_KERNEL = 5;
const CONV_BLOCKS = 2;
const ENCODER_LAYERS = 2;
const BATCH_NORM_EPS = 1e-5;
const LAYER_NORM_EPS = 1e-5;

export type FoldedConv = {
  /** Layout [out][kernel][in], already multiplied by BatchNorm scale. */
  weight: Float32Array;
  /** Layout [out], includes BatchNorm shift. */
  bias: Float32Array;
};

export type WordModel = {
  manifest: WordModelManifest;
  classes: string[];
  seq: number;
  aspect: number;
  posePoints: number[];
  featureCount: number;
  tensors: Readonly<Record<string, Float32Array>>;
  foldedConvs: readonly FoldedConv[];
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readPositiveInteger(value: unknown, path: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value <= 0) {
    throw new WordModelValidationError(`${path} must be a positive integer`);
  }
  return value;
}

function readNonNegativeInteger(value: unknown, path: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new WordModelValidationError(`${path} must be a non-negative integer`);
  }
  return value;
}

function readString(value: unknown, path: string): string {
  if (typeof value !== 'string' || value === '') {
    throw new WordModelValidationError(`${path} must be a non-empty string`);
  }
  return value;
}

function readShape(value: unknown, path: string): number[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new WordModelValidationError(`${path} must be a non-empty array`);
  }
  return value.map((entry, index) => readPositiveInteger(entry, `${path}[${index}]`));
}

function sameNumbers(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((value, index) => value === b[index]);
}

/** Validate the public/models/words/v1/model.json manifest. */
export function parseWordModelManifest(value: unknown): WordModelManifest {
  if (!isRecord(value)) {
    throw new WordModelValidationError('model manifest must be an object');
  }
  if (value['schemaVersion'] !== 1) {
    throw new WordModelValidationError('schemaVersion must be 1');
  }
  readString(value['id'], 'id');
  readString(value['version'], 'version');
  readString(value['file'], 'file');
  readString(value['sha256'], 'sha256');
  readNonNegativeInteger(value['sizeBytes'], 'sizeBytes');

  const rawClasses = value['classes'];
  if (!Array.isArray(rawClasses) || rawClasses.length !== WORD_CLASSES.length) {
    throw new WordModelValidationError(
      `classes must contain ${WORD_CLASSES.length} words; received ${
        Array.isArray(rawClasses) ? rawClasses.length : 'a non-array'
      }`,
    );
  }
  const classes: string[] = [];
  for (let i = 0; i < WORD_CLASSES.length; i++) {
    const expected = WORD_CLASSES[i];
    const actual: unknown = rawClasses[i];
    if (actual !== expected) {
      throw new WordModelValidationError(
        `classes[${i}] must be ${JSON.stringify(expected)}; received ${
          JSON.stringify(actual) ?? String(actual)
        }`,
      );
    }
    classes.push(actual as string);
  }

  if (value['seq'] !== WORD_SEQ) {
    throw new WordModelValidationError(`seq must be ${WORD_SEQ}`);
  }
  if (value['aspect'] !== WORD_ASPECT) {
    throw new WordModelValidationError(`aspect must be ${WORD_ASPECT}`);
  }
  if (!Array.isArray(value['posePoints']) || !sameNumbers(value['posePoints'] as number[], POSE_POINTS)) {
    throw new WordModelValidationError(
      `posePoints must be [${POSE_POINTS.join(', ')}]`,
    );
  }
  if (value['featureCount'] !== WORD_FEATURE_COUNT) {
    throw new WordModelValidationError(`featureCount must be ${WORD_FEATURE_COUNT}`);
  }
  if (value['dtype'] !== 'float32-le') {
    throw new WordModelValidationError('dtype must be "float32-le"');
  }

  const rawTensors = value['tensors'];
  if (!isRecord(rawTensors)) {
    throw new WordModelValidationError('tensors must be an object');
  }
  const tensors: Record<string, WordTensorSpec> = {};
  for (const [name, expectedShape] of Object.entries(WORD_TENSOR_SHAPES)) {
    const spec = rawTensors[name];
    if (!isRecord(spec)) {
      throw new WordModelValidationError(`tensors.${name} is missing`);
    }
    const shape = readShape(spec['shape'], `tensors.${name}.shape`);
    if (!sameNumbers(shape, expectedShape)) {
      throw new WordModelValidationError(
        `tensors.${name}.shape must be [${expectedShape.join(', ')}]`,
      );
    }
    const count = tensorCount(shape);
    if (spec['count'] !== count) {
      throw new WordModelValidationError(
        `tensors.${name}.count must be ${count}; received ${String(spec['count'])}`,
      );
    }
    const offset = readNonNegativeInteger(spec['offset'], `tensors.${name}.offset`);
    const totalFloats = Math.floor(Number(value['sizeBytes']) / 4);
    if (offset + count > totalFloats) {
      throw new WordModelValidationError(
        `tensors.${name} extends past the weights file (` +
          `${offset + count} > ${totalFloats} floats)`,
      );
    }
    tensors[name] = { shape, offset, count };
  }

  for (const key of ['architecture', 'featureRecipe', 'scores', 'sourceArtifacts']) {
    if (!isRecord(value[key])) {
      throw new WordModelValidationError(`${key} must be an object`);
    }
  }

  return {
    schemaVersion: 1,
    id: value['id'] as string,
    version: value['version'] as string,
    classes,
    seq: WORD_SEQ,
    aspect: WORD_ASPECT,
    posePoints: [...POSE_POINTS],
    featureCount: WORD_FEATURE_COUNT,
    file: value['file'] as string,
    sha256: value['sha256'] as string,
    sizeBytes: value['sizeBytes'] as number,
    dtype: 'float32-le',
    tensors,
    architecture: value['architecture'] as Record<string, unknown>,
    featureRecipe: value['featureRecipe'] as Record<string, unknown>,
    scores: value['scores'] as Record<string, unknown>,
    sourceArtifacts: value['sourceArtifacts'] as Record<string, unknown>,
  };
}

function requireTensor(
  tensors: Readonly<Record<string, Float32Array>>,
  name: string,
): Float32Array {
  const tensor = tensors[name];
  if (tensor === undefined) {
    throw new WordModelValidationError(`missing tensor ${name}`);
  }
  return tensor;
}

function foldConv(
  tensors: Readonly<Record<string, Float32Array>>,
  block: number,
): FoldedConv {
  const prefix = `convs.${block}`;
  const convWeight = requireTensor(tensors, `${prefix}.net.0.weight`);
  const convBias = requireTensor(tensors, `${prefix}.net.0.bias`);
  const gamma = requireTensor(tensors, `${prefix}.net.1.weight`);
  const beta = requireTensor(tensors, `${prefix}.net.1.bias`);
  const mean = requireTensor(tensors, `${prefix}.net.1.running_mean`);
  const variance = requireTensor(tensors, `${prefix}.net.1.running_var`);

  const weight = new Float32Array(
    MODEL_DIM * CONV_KERNEL * MODEL_DIM,
  );
  const bias = new Float32Array(MODEL_DIM);
  for (let out = 0; out < MODEL_DIM; out++) {
    const invStd = 1 / Math.sqrt((variance[out] ?? 0) + BATCH_NORM_EPS);
    const scale = (gamma[out] ?? 0) * invStd;
    bias[out] =
      ((convBias[out] ?? 0) - (mean[out] ?? 0)) * scale + (beta[out] ?? 0);
    for (let kernel = 0; kernel < CONV_KERNEL; kernel++) {
      const targetBase = (out * CONV_KERNEL + kernel) * MODEL_DIM;
      for (let input = 0; input < MODEL_DIM; input++) {
        const sourceIndex =
          (out * MODEL_DIM + input) * CONV_KERNEL + kernel;
        weight[targetBase + input] =
          (convWeight[sourceIndex] ?? 0) * scale;
      }
    }
  }
  return { weight, bias };
}

/**
 * Turn the manifest and fetched weights.bin into a runnable model. Tensor
 * shapes, file size, offsets and finite values are validated up front.
 */
export function loadWordModel(
  manifest: WordModelManifest,
  buffer: ArrayBuffer,
): WordModel {
  if (buffer.byteLength !== manifest.sizeBytes) {
    throw new WordModelValidationError(
      `weights file is ${buffer.byteLength} bytes; expected ${manifest.sizeBytes}`,
    );
  }
  if (buffer.byteLength % 4 !== 0) {
    throw new WordModelValidationError('weights file size must be a multiple of 4');
  }
  const all = new Float32Array(buffer);
  const tensors: Record<string, Float32Array> = {};
  for (const [name, spec] of Object.entries(manifest.tensors)) {
    const slice = all.subarray(spec.offset, spec.offset + spec.count);
    for (let i = 0; i < slice.length; i++) {
      const value = slice[i];
      if (value === undefined || !Number.isFinite(value)) {
        throw new WordModelValidationError(
          `tensors.${name}[${i}] must be a finite number`,
        );
      }
    }
    tensors[name] = slice;
  }

  const foldedConvs: FoldedConv[] = [];
  for (let block = 0; block < CONV_BLOCKS; block++) {
    foldedConvs.push(foldConv(tensors, block));
  }

  return {
    manifest,
    classes: [...manifest.classes],
    seq: manifest.seq,
    aspect: manifest.aspect,
    posePoints: [...manifest.posePoints],
    featureCount: manifest.featureCount,
    tensors,
    foldedConvs,
  };
}

export function parseWordModel(
  rawManifest: unknown,
  buffer: ArrayBuffer,
): WordModel {
  return loadWordModel(parseWordModelManifest(rawManifest), buffer);
}

function gelu(value: number): number {
  return 0.5 * value * (1 + erf(value / Math.SQRT2));
}

/**
 * Abramowitz & Stegun 7.1.26 error function approximation (max error 1.5e-7).
 * PyTorch's default GELU uses the exact erf, and this is well inside the
 * parity tolerance.
 */
function erf(value: number): number {
  if (value === 0) return 0;
  const sign = value < 0 ? -1 : 1;
  const x = Math.abs(value);
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
      0.284496736) *
      t +
      0.254829592) *
      t);
  return sign * (1 - poly * Math.exp(-x * x));
}

function applyGeluInPlace(values: Float32Array): void {
  for (let i = 0; i < values.length; i++) {
    values[i] = gelu(values[i] ?? 0);
  }
}

/** Multiply token-major input (tokens x inDim) by weight (outDim x inDim). */
function linearTimeMajor(
  input: Float32Array,
  tokens: number,
  inDim: number,
  outDim: number,
  weight: Float32Array,
  bias: Float32Array,
): Float32Array {
  const out = new Float32Array(tokens * outDim);
  for (let o = 0; o < outDim; o++) {
    const weightBase = o * inDim;
    const b = bias[o] ?? 0;
    for (let t = 0; t < tokens; t++) {
      const inputBase = t * inDim;
      let sum = b;
      for (let i = 0; i < inDim; i++) {
        sum += (input[inputBase + i] ?? 0) * (weight[weightBase + i] ?? 0);
      }
      out[t * outDim + o] = sum;
    }
  }
  return out;
}

function convBlock(input: Float32Array, conv: FoldedConv): Float32Array {
  const tokens = WORD_SEQ;
  const out = new Float32Array(tokens * MODEL_DIM);
  const acc = new Float32Array(tokens);
  for (let o = 0; o < MODEL_DIM; o++) {
    const b = conv.bias[o] ?? 0;
    for (let t = 0; t < tokens; t++) acc[t] = b;
    for (let kernel = 0; kernel < CONV_KERNEL; kernel++) {
      const weightBase = (o * CONV_KERNEL + kernel) * MODEL_DIM;
      for (let sourceTime = 0; sourceTime < tokens; sourceTime++) {
        const targetTime = sourceTime - kernel + 2;
        if (targetTime < 0 || targetTime >= tokens) continue;
        const inputBase = sourceTime * MODEL_DIM;
        let sum = 0;
        for (let i = 0; i < MODEL_DIM; i++) {
          sum +=
            (input[inputBase + i] ?? 0) *
            (conv.weight[weightBase + i] ?? 0);
        }
        acc[targetTime] = (acc[targetTime] ?? 0) + sum;
      }
    }
    for (let t = 0; t < tokens; t++) {
      out[t * MODEL_DIM + o] =
        (input[t * MODEL_DIM + o] ?? 0) + gelu(acc[t] ?? 0);
    }
  }
  return out;
}

function layerNorm(
  input: Float32Array,
  tokens: number,
  weight: Float32Array,
  bias: Float32Array,
): Float32Array {
  const out = new Float32Array(tokens * MODEL_DIM);
  for (let t = 0; t < tokens; t++) {
    const base = t * MODEL_DIM;
    let mean = 0;
    for (let d = 0; d < MODEL_DIM; d++) mean += input[base + d] ?? 0;
    mean /= MODEL_DIM;
    let variance = 0;
    for (let d = 0; d < MODEL_DIM; d++) {
      const diff = (input[base + d] ?? 0) - mean;
      variance += diff * diff;
    }
    variance /= MODEL_DIM;
    const invStd = 1 / Math.sqrt(variance + LAYER_NORM_EPS);
    for (let d = 0; d < MODEL_DIM; d++) {
      const normalized = ((input[base + d] ?? 0) - mean) * invStd;
      out[base + d] =
        normalized * (weight[d] ?? 0) + (bias[d] ?? 0);
    }
  }
  return out;
}

function scaledDotAttention(
  query: Float32Array,
  key: Float32Array,
  value: Float32Array,
): Float32Array {
  const tokens = WORD_SEQ;
  const context = new Float32Array(tokens * MODEL_DIM);
  const scores = new Float64Array(tokens);
  const scale = 1 / Math.sqrt(HEAD_DIM);
  for (let t = 0; t < tokens; t++) {
    for (let head = 0; head < HEAD_COUNT; head++) {
      const headOffset = head * HEAD_DIM;
      const qBase = t * MODEL_DIM + headOffset;
      let maxScore = -Infinity;
      for (let s = 0; s < tokens; s++) {
        const kBase = s * MODEL_DIM + headOffset;
        let dot = 0;
        for (let d = 0; d < HEAD_DIM; d++) {
          dot += (query[qBase + d] ?? 0) * (key[kBase + d] ?? 0);
        }
        const score = dot * scale;
        scores[s] = score;
        if (score > maxScore) maxScore = score;
      }
      let denominator = 0;
      for (let s = 0; s < tokens; s++) {
        const exp = Math.exp((scores[s] ?? 0) - maxScore);
        scores[s] = exp;
        denominator += exp;
      }
      for (let s = 0; s < tokens; s++) scores[s] = (scores[s] ?? 0) / denominator;
      for (let d = 0; d < HEAD_DIM; d++) {
        let sum = 0;
        for (let s = 0; s < tokens; s++) {
          sum +=
            (scores[s] ?? 0) *
            (value[s * MODEL_DIM + headOffset + d] ?? 0);
        }
        context[qBase + d] = sum;
      }
    }
  }
  return context;
}

function transformerLayer(
  input: Float32Array,
  tensors: Readonly<Record<string, Float32Array>>,
  layer: number,
): Float32Array {
  const prefix = `encoder.layers.${layer}`;
  const norm1Weight = requireTensor(tensors, `${prefix}.norm1.weight`);
  const norm1Bias = requireTensor(tensors, `${prefix}.norm1.bias`);
  const norm2Weight = requireTensor(tensors, `${prefix}.norm2.weight`);
  const norm2Bias = requireTensor(tensors, `${prefix}.norm2.bias`);
  const inProjWeight = requireTensor(
    tensors,
    `${prefix}.self_attn.in_proj_weight`,
  );
  const inProjBias = requireTensor(
    tensors,
    `${prefix}.self_attn.in_proj_bias`,
  );
  const outProjWeight = requireTensor(
    tensors,
    `${prefix}.self_attn.out_proj.weight`,
  );
  const outProjBias = requireTensor(
    tensors,
    `${prefix}.self_attn.out_proj.bias`,
  );
  const linear1Weight = requireTensor(tensors, `${prefix}.linear1.weight`);
  const linear1Bias = requireTensor(tensors, `${prefix}.linear1.bias`);
  const linear2Weight = requireTensor(tensors, `${prefix}.linear2.weight`);
  const linear2Bias = requireTensor(tensors, `${prefix}.linear2.bias`);

  const tokens = WORD_SEQ;
  const projSize = MODEL_DIM * MODEL_DIM;

  const normalized1 = layerNorm(input, tokens, norm1Weight, norm1Bias);
  const query = linearTimeMajor(
    normalized1,
    tokens,
    MODEL_DIM,
    MODEL_DIM,
    inProjWeight.subarray(0, projSize),
    inProjBias.subarray(0, MODEL_DIM),
  );
  const key = linearTimeMajor(
    normalized1,
    tokens,
    MODEL_DIM,
    MODEL_DIM,
    inProjWeight.subarray(projSize, projSize * 2),
    inProjBias.subarray(MODEL_DIM, MODEL_DIM * 2),
  );
  const value = linearTimeMajor(
    normalized1,
    tokens,
    MODEL_DIM,
    MODEL_DIM,
    inProjWeight.subarray(projSize * 2, projSize * 3),
    inProjBias.subarray(MODEL_DIM * 2, MODEL_DIM * 3),
  );
  const context = scaledDotAttention(query, key, value);
  const attention = linearTimeMajor(
    context,
    tokens,
    MODEL_DIM,
    MODEL_DIM,
    outProjWeight,
    outProjBias,
  );
  const afterAttention = new Float32Array(tokens * MODEL_DIM);
  for (let i = 0; i < afterAttention.length; i++) {
    afterAttention[i] = (input[i] ?? 0) + (attention[i] ?? 0);
  }

  const normalized2 = layerNorm(afterAttention, tokens, norm2Weight, norm2Bias);
  const feedForward1 = linearTimeMajor(
    normalized2,
    tokens,
    MODEL_DIM,
    FF_DIM,
    linear1Weight,
    linear1Bias,
  );
  applyGeluInPlace(feedForward1);
  const feedForward2 = linearTimeMajor(
    feedForward1,
    tokens,
    FF_DIM,
    MODEL_DIM,
    linear2Weight,
    linear2Bias,
  );
  const output = new Float32Array(tokens * MODEL_DIM);
  for (let i = 0; i < output.length; i++) {
    output[i] = (afterAttention[i] ?? 0) + (feedForward2[i] ?? 0);
  }
  return output;
}

/**
 * Run the frozen word model on one 32 x 198 feature tensor. Returns the 20
 * softmax probabilities in frozen WORD_CLASSES order.
 */
export function predictWord(model: WordModel, features: Float32Array): number[] {
  const expected = WORD_SEQ * WORD_FEATURE_COUNT;
  if (features.length !== expected) {
    throw new Error(
      `word features must have ${expected} values; received ${features.length}`,
    );
  }
  for (let i = 0; i < features.length; i++) {
    if (!Number.isFinite(features[i])) {
      throw new Error(`word features[${i}] must be finite`);
    }
  }

  const tensors = model.tensors;
  const stemWeight = requireTensor(tensors, 'stem.weight');
  const stemBias = requireTensor(tensors, 'stem.bias');
  let hidden = linearTimeMajor(
    features,
    WORD_SEQ,
    WORD_FEATURE_COUNT,
    MODEL_DIM,
    stemWeight,
    stemBias,
  );
  const conv0 = model.foldedConvs[0];
  const conv1 = model.foldedConvs[1];
  if (conv0 === undefined || conv1 === undefined) {
    throw new WordModelValidationError('word model is missing conv blocks');
  }
  hidden = convBlock(hidden, conv0);
  hidden = convBlock(hidden, conv1);

  const position = requireTensor(tensors, 'pos');
  for (let i = 0; i < hidden.length; i++) {
    hidden[i] = (hidden[i] ?? 0) + (position[i] ?? 0);
  }

  for (let layer = 0; layer < ENCODER_LAYERS; layer++) {
    hidden = transformerLayer(hidden, tensors, layer);
  }

  const pooled = new Float32Array(MODEL_DIM);
  for (let d = 0; d < MODEL_DIM; d++) {
    let sum = 0;
    for (let t = 0; t < WORD_SEQ; t++) {
      sum += hidden[t * MODEL_DIM + d] ?? 0;
    }
    pooled[d] = sum / WORD_SEQ;
  }

  const headNormWeight = requireTensor(tensors, 'head.0.weight');
  const headNormBias = requireTensor(tensors, 'head.0.bias');
  const headWeight = requireTensor(tensors, 'head.2.weight');
  const headBias = requireTensor(tensors, 'head.2.bias');

  const normalizedHead = layerNorm(pooled, 1, headNormWeight, headNormBias);
  const logits = linearTimeMajor(
    normalizedHead,
    1,
    MODEL_DIM,
    WORD_CLASSES.length,
    headWeight,
    headBias,
  );

  let maxLogit = -Infinity;
  for (let i = 0; i < WORD_CLASSES.length; i++) {
    const value = logits[i] ?? 0;
    if (value > maxLogit) maxLogit = value;
  }
  const probabilities: number[] = [];
  let total = 0;
  for (let i = 0; i < WORD_CLASSES.length; i++) {
    const exp = Math.exp((logits[i] ?? 0) - maxLogit);
    probabilities.push(exp);
    total += exp;
  }
  return probabilities.map((value) => value / total);
}
