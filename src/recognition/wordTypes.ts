/** Constants, validation types and display labels for the v2 word model. */

/**
 * Fixed frame geometry shared by the ONNX model and the 32 x 198 feature
 * recipe. The word list itself is never hardcoded here: it is read from
 * words_config.json at runtime.
 */
export const WORD_SEQ = 32;
export const WORD_POINT_COUNT = 49;
export const WORD_FRAME_LENGTH = WORD_POINT_COUNT * 2;
export const POSE_POINTS: readonly number[] = [0, 11, 12, 13, 14, 15, 16];
export const WORD_FEATURE_COUNT = 198;

export class WordModelValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WordModelValidationError';
  }
}

export type WordConfigScores = {
  testTop1: number | null;
  testTop3: number | null;
  testRecordings: number | null;
  testSigners: number | null;
};

export type WordConfig = {
  words: readonly string[];
  seq: number;
  /** Training aspect recorded by the supplied config (0.75). */
  aspect: number;
  posePoints: readonly number[];
  featureCount: number;
  scores: WordConfigScores;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function sameNumbers(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((value, index) => value === b[index]);
}

function readOptionalFinite(value: unknown, path: string): number | null {
  if (value === undefined) return null;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new WordModelValidationError(`${path} must be a finite number`);
  }
  return value;
}

function readOptionalCount(value: unknown, path: string): number | null {
  if (value === undefined) return null;
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new WordModelValidationError(`${path} must be a non-negative integer`);
  }
  return value;
}

/**
 * Validate a supplied words_config.json payload. The word list is taken from
 * the file as-is and may contain any number of non-empty, unique strings.
 */
export function parseWordConfig(value: unknown): WordConfig {
  if (!isRecord(value)) {
    throw new WordModelValidationError('word config must be an object');
  }

  const rawWords = value['words'];
  if (!Array.isArray(rawWords) || rawWords.length === 0) {
    throw new WordModelValidationError('words must be a non-empty array');
  }
  const words: string[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < rawWords.length; i++) {
    const entry: unknown = rawWords[i];
    if (typeof entry !== 'string' || entry === '') {
      throw new WordModelValidationError(
        `words[${i}] must be a non-empty string`,
      );
    }
    if (seen.has(entry)) {
      throw new WordModelValidationError(`words[${i}] is a duplicate: ${JSON.stringify(entry)}`);
    }
    seen.add(entry);
    words.push(entry);
  }

  if (value['seq'] !== WORD_SEQ) {
    throw new WordModelValidationError(`seq must be ${WORD_SEQ}`);
  }
  const aspect = value['aspect'];
  if (typeof aspect !== 'number' || !Number.isFinite(aspect) || aspect <= 0) {
    throw new WordModelValidationError('aspect must be a positive finite number');
  }
  if (
    !Array.isArray(value['pose_points']) ||
    !value['pose_points'].every((entry) => typeof entry === 'number') ||
    !sameNumbers(value['pose_points'] as number[], POSE_POINTS)
  ) {
    throw new WordModelValidationError(
      `pose_points must be [${POSE_POINTS.join(', ')}]`,
    );
  }
  if (value['features'] !== WORD_FEATURE_COUNT) {
    throw new WordModelValidationError(`features must be ${WORD_FEATURE_COUNT}`);
  }

  return {
    words,
    seq: WORD_SEQ,
    aspect,
    posePoints: [...POSE_POINTS],
    featureCount: WORD_FEATURE_COUNT,
    scores: {
      testTop1: readOptionalFinite(value['test_top1'], 'test_top1'),
      testTop3: readOptionalFinite(value['test_top3'], 'test_top3'),
      testRecordings: readOptionalCount(value['test_recordings'], 'test_recordings'),
      testSigners: readOptionalCount(value['test_signers'], 'test_signers'),
    },
  };
}

/** Display labels for multi-word classes and accepted aliases. */
const WORD_DISPLAY_LABELS: Readonly<Record<string, string>> = {
  thankyou: 'thank you',
  wake: 'wake / awake',
  listen: 'listen / hear',
  look: 'look / see',
  mouth: 'mouth / lips',
  pen: 'pen / pencil',
};

export function wordLabel(word: string): string {
  return Object.prototype.hasOwnProperty.call(WORD_DISPLAY_LABELS, word)
    ? (WORD_DISPLAY_LABELS[word] ?? word)
    : word;
}
