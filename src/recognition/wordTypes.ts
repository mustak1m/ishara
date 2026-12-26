/** Constants and validation types for the frozen 20-word model (v1). */

/**
 * Frozen word order from ml/words/words_config.json. Do not reorder or edit
 * without exporting a new model version.
 */
export const WORD_CLASSES: readonly string[] = [
  'hello',
  'thankyou',
  'please',
  'yes',
  'no',
  'where',
  'who',
  'why',
  'wait',
  'go',
  'finish',
  'now',
  'later',
  'tomorrow',
  'yesterday',
  'water',
  'drink',
  'sick',
  'find',
  'bye',
];

export const WORD_SEQ = 32;
export const WORD_ASPECT = 0.75;
export const POSE_POINTS: readonly number[] = [0, 11, 12, 13, 14, 15, 16];
export const WORD_POINT_COUNT = 49;
export const WORD_FEATURE_COUNT = 198;

/** Display labels for the few multi-word classes (model classes stay frozen). */
const WORD_DISPLAY_LABELS: Readonly<Record<string, string>> = {
  thankyou: 'thank you',
};

export function wordLabel(word: string): string {
  return WORD_DISPLAY_LABELS[word] ?? word;
}

export class WordModelValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WordModelValidationError';
  }
}

export type WordTensorShape = readonly number[];

/** Expected tensor names and shapes from the exported PyTorch state_dict. */
export const WORD_TENSOR_SHAPES: Readonly<Record<string, WordTensorShape>> = {
  pos: [1, WORD_SEQ, 192],
  'stem.weight': [192, WORD_FEATURE_COUNT],
  'stem.bias': [192],
  'convs.0.net.0.weight': [192, 192, 5],
  'convs.0.net.0.bias': [192],
  'convs.0.net.1.weight': [192],
  'convs.0.net.1.bias': [192],
  'convs.0.net.1.running_mean': [192],
  'convs.0.net.1.running_var': [192],
  'convs.1.net.0.weight': [192, 192, 5],
  'convs.1.net.0.bias': [192],
  'convs.1.net.1.weight': [192],
  'convs.1.net.1.bias': [192],
  'convs.1.net.1.running_mean': [192],
  'convs.1.net.1.running_var': [192],
  'encoder.layers.0.self_attn.in_proj_weight': [576, 192],
  'encoder.layers.0.self_attn.in_proj_bias': [576],
  'encoder.layers.0.self_attn.out_proj.weight': [192, 192],
  'encoder.layers.0.self_attn.out_proj.bias': [192],
  'encoder.layers.0.linear1.weight': [384, 192],
  'encoder.layers.0.linear1.bias': [384],
  'encoder.layers.0.linear2.weight': [192, 384],
  'encoder.layers.0.linear2.bias': [192],
  'encoder.layers.0.norm1.weight': [192],
  'encoder.layers.0.norm1.bias': [192],
  'encoder.layers.0.norm2.weight': [192],
  'encoder.layers.0.norm2.bias': [192],
  'encoder.layers.1.self_attn.in_proj_weight': [576, 192],
  'encoder.layers.1.self_attn.in_proj_bias': [576],
  'encoder.layers.1.self_attn.out_proj.weight': [192, 192],
  'encoder.layers.1.self_attn.out_proj.bias': [192],
  'encoder.layers.1.linear1.weight': [384, 192],
  'encoder.layers.1.linear1.bias': [384],
  'encoder.layers.1.linear2.weight': [192, 384],
  'encoder.layers.1.linear2.bias': [192],
  'encoder.layers.1.norm1.weight': [192],
  'encoder.layers.1.norm1.bias': [192],
  'encoder.layers.1.norm2.weight': [192],
  'encoder.layers.1.norm2.bias': [192],
  'head.0.weight': [192],
  'head.0.bias': [192],
  'head.2.weight': [WORD_CLASSES.length, 192],
  'head.2.bias': [WORD_CLASSES.length],
};

export const WORD_TENSOR_NAMES = Object.keys(WORD_TENSOR_SHAPES);

export type WordTensorSpec = {
  shape: number[];
  offset: number;
  count: number;
};

export type WordModelManifest = {
  schemaVersion: number;
  id: string;
  version: string;
  classes: string[];
  seq: number;
  aspect: number;
  posePoints: number[];
  featureCount: number;
  file: string;
  sha256: string;
  sizeBytes: number;
  dtype: string;
  tensors: Record<string, WordTensorSpec>;
  architecture: Record<string, unknown>;
  featureRecipe: Record<string, unknown>;
  scores: Record<string, unknown>;
  sourceArtifacts: Record<string, unknown>;
};

export function tensorCount(shape: readonly number[]): number {
  let count = 1;
  for (const dimension of shape) {
    if (!Number.isInteger(dimension) || dimension <= 0) {
      throw new WordModelValidationError('tensor dimensions must be positive integers');
    }
    count *= dimension;
  }
  return count;
}
