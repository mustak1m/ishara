/**
 * Easy-to-change word-recognition tuning values.
 *
 * Keep these together so the pause length and confidence threshold can be
 * adjusted without touching the UI or capture logic.
 */

/** How long the hands must stay still before a sign is captured. */
export const WORD_PAUSE_LENGTH_MS = 600;

/** A hand may vanish this long (motion blur) without ending the sign. */
export const WORD_LOST_GRACE_MS = 300;

/** Frames kept after the last movement; the rest of the pause is dropped. */
export const WORD_TAIL_FRAMES = 3;

/** Words below this confidence are underlined and can be corrected. */
export const WORD_CONFIDENCE_THRESHOLD = 0.6;

/** Guesses weaker than this are not added to the sentence. Tune if needed. */
export const WORD_MIN_ADD_CONFIDENCE = 0.35;

/** Shorter captures are usually the hands moving back, not a sign. */
export const WORD_MIN_SIGN_FRAMES = 7;

/** Mean per-frame hand-landmark movement below this counts as "still". */
export const WORD_STILLNESS_MOTION = 0.008;

/** A sign is taken after this long even if the hands never settle. */
export const WORD_MAX_CAPTURE_MS = 3000;

/** The notebook preprocessing needs at least three kept hand frames. */
export const WORD_MIN_CAPTURE_FRAMES = 3;
