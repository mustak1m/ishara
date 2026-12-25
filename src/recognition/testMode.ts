import { LETTER_CLASSES } from './types';

/** Each test letter is shown for this long. */
export const TEST_DURATION_MS = 4000;
/** Only frames in the final second of a letter count as votes. */
export const TEST_FINAL_WINDOW_MS = 1000;
/** The frozen model has 24 static letters. */
export const TEST_TOTAL_LETTERS = LETTER_CLASSES.length;
/** Shown when no hand / no usable letter was seen for a letter. */
export const NO_TEST_LETTER = '–';

export type TestMistake = {
  expected: string;
  got: string;
};

export type TestResult = {
  total: number;
  correct: number;
  mistakes: TestMistake[];
  /** Whether personal ("Teach my hand") samples were used for this run. */
  personalSamplesUsed: boolean;
};

export type TestSession = {
  /** The 24 letters in random order (a permutation of the frozen classes). */
  order: string[];
  /** Index into `order` of the letter currently being tested. */
  index: number;
  /** Performance-clock time at which the current letter's window ends. */
  deadlineMs: number;
  /** Letters observed during the final second of the current letter. */
  votes: string[];
  correct: number;
  mistakes: TestMistake[];
  personalSamplesUsed: boolean;
  result: TestResult | null;
};

export type CreateTestSessionOptions = {
  nowMs: number;
  /** Off by default; only pass true when the user explicitly enabled it. */
  personalSamplesUsed?: boolean;
  /** Injectable random source in [0, 1) for deterministic tests. */
  rng?: () => number;
};

function shuffledClasses(rng: () => number): string[] {
  const order = [...LETTER_CLASSES];
  for (let i = order.length - 1; i > 0; i--) {
    const roll = rng();
    if (!Number.isFinite(roll) || roll < 0 || roll >= 1) {
      throw new Error('rng must return a finite number in [0, 1)');
    }
    const j = Math.floor(roll * (i + 1));
    const current = order[i];
    const other = order[j];
    if (current === undefined || other === undefined) continue;
    order[i] = other;
    order[j] = current;
  }
  return order;
}

/**
 * Start a test run over all 24 letters in random order. The first letter's
 * 4-second window starts immediately at `nowMs`.
 */
export function createTestSession({
  nowMs,
  personalSamplesUsed = false,
  rng = Math.random,
}: CreateTestSessionOptions): TestSession {
  if (!Number.isFinite(nowMs)) {
    throw new Error('nowMs must be finite');
  }
  return {
    order: shuffledClasses(rng),
    index: 0,
    deadlineMs: nowMs + TEST_DURATION_MS,
    votes: [],
    correct: 0,
    mistakes: [],
    personalSamplesUsed,
    result: null,
  };
}

/** Letter currently being tested, or null once the run is finished. */
export function currentTestLetter(session: TestSession): string | null {
  if (session.result !== null) return null;
  return session.order[session.index] ?? null;
}

/** Whole seconds shown on the countdown (4 at the start, 0 at the deadline). */
export function secondsRemaining(deadlineMs: number, nowMs: number): number {
  if (!Number.isFinite(deadlineMs) || !Number.isFinite(nowMs)) {
    throw new Error('deadlineMs and nowMs must be finite');
  }
  return Math.max(0, Math.ceil((deadlineMs - nowMs) / 1000));
}

/**
 * Majority vote among the letters observed during the final second.
 * Ties keep the candidate first seen; no votes yields NO_TEST_LETTER.
 */
export function pickMajorityVote(votes: readonly string[]): string {
  const counts = new Map<string, number>();
  for (const vote of votes) {
    counts.set(vote, (counts.get(vote) ?? 0) + 1);
  }
  let best = NO_TEST_LETTER;
  let bestCount = 0;
  let found = false;
  for (const [letter, count] of counts) {
    if (!found || count > bestCount) {
      best = letter;
      bestCount = count;
      found = true;
    }
  }
  return best;
}

/**
 * Advance the test run by one video frame.
 *
 * Mirrors legacy/ishara.html's test loop: frames count as votes only while
 * less than one second remains (`deadlineMs - nowMs < 1000`), including the
 * frame that reaches or passes the deadline. When nowMs >= deadlineMs the
 * majority vote is scored against the expected letter and the next 4-second
 * window starts at `nowMs + 4000`, or the run finishes with a TestResult.
 *
 * Pure: returns a new session and never mutates `session`.
 */
export function advanceTest(
  session: TestSession,
  nowMs: number,
  observedLetter: string | null,
): TestSession {
  if (!Number.isFinite(nowMs)) {
    throw new Error('nowMs must be finite');
  }
  if (session.result !== null) return session;

  const observed = observedLetter ?? NO_TEST_LETTER;
  if (observed !== NO_TEST_LETTER && !LETTER_CLASSES.includes(observed)) {
    throw new Error(
      `observed letter must be one of the 24 classes or ${NO_TEST_LETTER}; received ${observed}`,
    );
  }

  const left = session.deadlineMs - nowMs;
  const votes =
    left < TEST_FINAL_WINDOW_MS ? [...session.votes, observed] : session.votes;

  if (left > 0) {
    return votes === session.votes ? session : { ...session, votes };
  }

  const expected = session.order[session.index];
  if (expected === undefined) return session;
  const got = pickMajorityVote(votes);
  const correct = session.correct + (got === expected ? 1 : 0);
  const mistakes =
    got === expected ? session.mistakes : [...session.mistakes, { expected, got }];
  const nextIndex = session.index + 1;

  if (nextIndex >= session.order.length) {
    return {
      ...session,
      index: nextIndex,
      votes: [],
      correct,
      mistakes,
      result: {
        total: session.order.length,
        correct,
        mistakes: mistakes.map((mistake) => ({ ...mistake })),
        personalSamplesUsed: session.personalSamplesUsed,
      },
    };
  }

  return {
    ...session,
    index: nextIndex,
    deadlineMs: nowMs + TEST_DURATION_MS,
    votes: [],
    correct,
    mistakes,
  };
}

/** Prototype-style single-line summary including the personal-samples mode. */
export function formatTestResult(result: TestResult): string {
  const wrong =
    result.mistakes.length === 0
      ? ''
      : `. Wrong: ${result.mistakes
          .map((mistake) => `${mistake.expected}→${mistake.got}`)
          .join(', ')}`;
  const mode = result.personalSamplesUsed ? 'with your taught samples' : 'model only';
  return `Score: ${result.correct}/${result.total}${wrong} (${mode})`;
}
