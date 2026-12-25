import { describe, expect, it } from 'vitest';
import {
  advanceTest,
  createTestSession,
  currentTestLetter,
  formatTestResult,
  NO_TEST_LETTER,
  pickMajorityVote,
  secondsRemaining,
  TEST_DURATION_MS,
  TEST_FINAL_WINDOW_MS,
  TEST_TOTAL_LETTERS,
  type TestResult,
  type TestSession,
} from '../src/recognition/testMode';
import { LETTER_CLASSES } from '../src/recognition/types';

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

/** A running session with a known letter order for scoring tests. */
function orderedSession(
  personalSamplesUsed = false,
  deadlineMs = TEST_DURATION_MS,
): TestSession {
  return {
    order: [...LETTER_CLASSES],
    index: 0,
    deadlineMs,
    votes: [],
    correct: 0,
    mistakes: [],
    personalSamplesUsed,
    result: null,
  };
}

function resultOf(correct: number, mistakes: TestResult['mistakes'], personalSamplesUsed = false): TestResult {
  return { total: TEST_TOTAL_LETTERS, correct, mistakes, personalSamplesUsed };
}

describe('test-mode constants', () => {
  it('matches the prototype timing and letter count', () => {
    expect(TEST_TOTAL_LETTERS).toBe(24);
    expect(TEST_DURATION_MS).toBe(4000);
    expect(TEST_FINAL_WINDOW_MS).toBe(1000);
    expect(NO_TEST_LETTER).toBe('–');
  });
});

describe('createTestSession', () => {
  it('shuffles all 24 frozen letters once and starts with a 4 s window', () => {
    const session = createTestSession({ nowMs: 1000, rng: seeded(42) });

    expect(session.order).toHaveLength(24);
    expect(new Set(session.order)).toEqual(new Set(LETTER_CLASSES));
    expect([...session.order].sort()).toEqual([...LETTER_CLASSES].sort());
    expect(session.index).toBe(0);
    expect(session.deadlineMs).toBe(5000);
    expect(session.votes).toEqual([]);
    expect(session.correct).toBe(0);
    expect(session.mistakes).toEqual([]);
    expect(session.personalSamplesUsed).toBe(false);
    expect(session.result).toBeNull();
    expect(currentTestLetter(session)).toBe(session.order[0]);
    expect(session.order).not.toBe(LETTER_CLASSES);
  });

  it('is deterministic for a given random source and keeps order in a seeded run', () => {
    const a = createTestSession({ nowMs: 0, rng: seeded(7) });
    const b = createTestSession({ nowMs: 0, rng: seeded(7) });
    const c = createTestSession({ nowMs: 0, rng: seeded(8) });
    expect(a.order).toEqual(b.order);
    expect(a.order).not.toEqual(c.order);
  });

  it('records whether personal samples were enabled for the run', () => {
    expect(createTestSession({ nowMs: 0, personalSamplesUsed: true }).personalSamplesUsed).toBe(true);
  });

  it('validates nowMs and the random source range', () => {
    expect(() => createTestSession({ nowMs: Number.NaN })).toThrow(/nowMs must be finite/);
    expect(() => createTestSession({ nowMs: 0, rng: () => 1 })).toThrow(
      /rng must return a finite number in \[0, 1\)/,
    );
    expect(() => createTestSession({ nowMs: 0, rng: () => Number.NaN })).toThrow(
      /rng must return a finite number/,
    );
  });
});

describe('secondsRemaining', () => {
  it('reports whole seconds left, clamped at zero', () => {
    expect(secondsRemaining(4000, 0)).toBe(4);
    expect(secondsRemaining(4000, 1)).toBe(4);
    expect(secondsRemaining(4000, 1000)).toBe(3);
    expect(secondsRemaining(4000, 3001)).toBe(1);
    expect(secondsRemaining(4000, 4000)).toBe(0);
    expect(secondsRemaining(4000, 5000)).toBe(0);
    expect(() => secondsRemaining(Number.NaN, 0)).toThrow(/must be finite/);
  });
});

describe('voting window', () => {
  it('does not count frames before the final second (left == 1000 is out)', () => {
    const session = orderedSession(false, 4000);
    const before = advanceTest(session, 2500, 'A');
    expect(before.votes).toEqual([]);
    const boundary = advanceTest(before, 3000, 'A');
    expect(boundary.votes).toEqual([]);
    expect(boundary.votes).toBe(boundary.votes);
    expect(boundary.index).toBe(0);
  });

  it('counts every frame with less than 1 s left, including the deadline frame', () => {
    let session = orderedSession(false, 4000);
    session = advanceTest(session, 3001, 'A');
    expect(session.votes).toEqual(['A']);
    session = advanceTest(session, 3500, 'B');
    expect(session.votes).toEqual(['A', 'B']);
    // At the deadline the frame still votes, then the letter is scored.
    const scored = advanceTest(session, 4000, 'B');
    expect(scored.votes).toEqual([]);
    expect(scored.index).toBe(1);
    expect(scored.deadlineMs).toBe(8000);
    expect(scored.correct).toBe(0);
    expect(scored.mistakes).toEqual([{ expected: 'A', got: 'B' }]);
  });

  it('counts a null observation as the "–" vote', () => {
    let session = orderedSession(false, 4000);
    session = advanceTest(session, 3200, null);
    expect(session.votes).toEqual(['–']);
    const scored = advanceTest(session, 4000, null);
    expect(scored.mistakes).toEqual([{ expected: 'A', got: '–' }]);
  });

  it('uses the majority vote and can score correct', () => {
    let session = orderedSession(false, 4000);
    for (const [time, letter] of [
      [3100, 'A'],
      [3200, 'A'],
      [3300, 'A'],
      [3400, 'A'],
      [3500, 'A'],
    ] as const) {
      session = advanceTest(session, time, letter);
    }
    const scored = advanceTest(session, 4000, 'A');
    expect(scored.correct).toBe(1);
    expect(scored.mistakes).toEqual([]);
    expect(scored.index).toBe(1);
    expect(currentTestLetter(scored)).toBe('B');
  });

  it('starts the next 4 s window from the late frame time', () => {
    let session = orderedSession(false, 4000);
    // First frame after the deadline scores the letter and opens the next
    // window at nowMs + 4000 (not at the old deadline + 4000).
    session = advanceTest(session, 4200, 'A');
    expect(session.index).toBe(1);
    expect(session.deadlineMs).toBe(8200);
    expect(session.votes).toEqual([]);
    expect(session.correct).toBe(1);

    // Frames before the new final second do not vote.
    const early = advanceTest(session, 4500, 'B');
    expect(early).toBe(session);
    expect(early.deadlineMs).toBe(8200);
  });
});

describe('pickMajorityVote', () => {
  it('picks the most frequent observation', () => {
    expect(pickMajorityVote(['A', 'B', 'B', 'C', 'B'])).toBe('B');
    expect(pickMajorityVote(['A', '–', 'A'])).toBe('A');
    expect(pickMajorityVote(['–'])).toBe('–');
  });

  it('returns "–" for no votes', () => {
    expect(pickMajorityVote([])).toBe('–');
  });

  it('keeps the candidate first seen on a tie', () => {
    expect(pickMajorityVote(['A', 'B', 'B', 'A'])).toBe('A');
    expect(pickMajorityVote(['B', 'A', 'A', 'B'])).toBe('B');
    expect(pickMajorityVote(['C', 'A', 'A', 'C'])).toBe('C');
  });
});

describe('full test runs', () => {
  it('scores all 24 letters, keeps mistakes and reports the personal mode', () => {
    let session = createTestSession({
      nowMs: 0,
      personalSamplesUsed: true,
      rng: seeded(123),
    });
    let guard = 0;
    while (session.result === null) {
      guard++;
      if (guard > 30) throw new Error('test run did not finish');
      const expected = currentTestLetter(session);
      if (expected === null) throw new Error('missing current letter');
      session = advanceTest(session, session.deadlineMs - 500, expected);
      session = advanceTest(session, session.deadlineMs, expected);
    }

    expect(session.index).toBe(24);
    expect(currentTestLetter(session)).toBeNull();
    expect(session.result).toEqual({
      total: 24,
      correct: 24,
      mistakes: [],
      personalSamplesUsed: true,
    });
    expect(session.votes).toEqual([]);
  });

  it('records each wrong letter as expected -> got, in order', () => {
    let session = createTestSession({ nowMs: 0, rng: seeded(9) });
    const wrongFor = (expected: string, step: number): string => {
      const index = LETTER_CLASSES.indexOf(expected);
      return LETTER_CLASSES[(index + step) % LETTER_CLASSES.length] ?? 'A';
    };
    const planned: Array<{ expected: string; got: string }> = [];

    let index = 0;
    while (session.result === null) {
      const expected = currentTestLetter(session);
      if (expected === null) throw new Error('missing current letter');
      const observed = index === 2 || index === 5 ? wrongFor(expected, index) : expected;
      if (observed !== expected) planned.push({ expected, got: observed });
      session = advanceTest(session, session.deadlineMs - 400, observed);
      session = advanceTest(session, session.deadlineMs, observed);
      index++;
    }

    expect(index).toBe(24);
    expect(planned).toHaveLength(2);
    expect(session.result).toEqual({
      total: 24,
      correct: 22,
      mistakes: planned,
      personalSamplesUsed: false,
    });
  });

  it('treats no hand for a whole letter as wrong and ignores later frames', () => {
    const session = orderedSession(false, 4000);
    const scored = advanceTest(session, 4000, null);
    expect(scored.mistakes).toEqual([{ expected: 'A', got: '–' }]);
    expect(scored.result).toBeNull();

    let done = createTestSession({ nowMs: 0, rng: seeded(1) });
    let guard = 0;
    while (done.result === null) {
      guard++;
      if (guard > 30) throw new Error('test run did not finish');
      const expected = currentTestLetter(done);
      if (expected === null) throw new Error('missing current letter');
      done = advanceTest(done, done.deadlineMs - 100, expected);
      done = advanceTest(done, done.deadlineMs, expected);
    }
    expect(advanceTest(done, 999999, 'A')).toBe(done);
    expect(advanceTest(done, 999999, null)).toBe(done);
    expect(done.result?.correct).toBe(24);
  });

  it('validates the observed letter and timestamp', () => {
    const session = orderedSession();
    expect(() => advanceTest(session, 0, 'J')).toThrow(
      /observed letter must be one of the 24 classes or –; received J/,
    );
    expect(() => advanceTest(session, 0, 'Z')).toThrow(/observed letter/);
    expect(() => advanceTest(session, 0, 'hello')).toThrow(/observed letter/);
    expect(() => advanceTest(session, Number.NaN, 'A')).toThrow(/nowMs must be finite/);
    expect(advanceTest(session, 0, '–').votes).toEqual([]);
    expect(() => advanceTest(session, 3001, '–')).not.toThrow();
  });
});

describe('formatTestResult', () => {
  it('matches the prototype wording and states the personal mode', () => {
    expect(formatTestResult(resultOf(24, [], false))).toBe('Score: 24/24 (model only)');
    expect(formatTestResult(resultOf(24, [], true))).toBe(
      'Score: 24/24 (with your taught samples)',
    );
    expect(
      formatTestResult(
        resultOf(22, [
          { expected: 'A', got: 'C' },
          { expected: 'B', got: '–' },
        ], false),
      ),
    ).toBe('Score: 22/24. Wrong: A→C, B→– (model only)');
    expect(
      formatTestResult(resultOf(23, [{ expected: 'D', got: 'A' }], true)),
    ).toBe('Score: 23/24. Wrong: D→A (with your taught samples)');
  });
});
