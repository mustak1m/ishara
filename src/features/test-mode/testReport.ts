import type { TestMistake, TestResult } from '../../recognition/testMode';

export type TestReport = {
  kind: 'ishara-test-result';
  schemaVersion: 1;
  savedAt: string;
  total: number;
  correct: number;
  mistakes: TestMistake[];
  personalSamplesUsed: boolean;
  note: string;
};

export const TEST_REPORT_NOTE =
  'Single-run test-mode score from Ishara (24 static letters, one session). Not an accuracy measurement on people outside the training data; correctness has not been verified by an ASL-fluent reviewer. Personal sample data is not included.';

function assertValidDate(date: Date): void {
  if (Number.isNaN(date.getTime())) {
    throw new Error('savedAt must be a valid date');
  }
}

/** Build the savable score/mistakes report. It never includes personal samples. */
export function buildTestReport(result: TestResult, savedAt: Date = new Date()): TestReport {
  assertValidDate(savedAt);
  return {
    kind: 'ishara-test-result',
    schemaVersion: 1,
    savedAt: savedAt.toISOString(),
    total: result.total,
    correct: result.correct,
    mistakes: result.mistakes.map((mistake) => ({
      expected: mistake.expected,
      got: mistake.got,
    })),
    personalSamplesUsed: result.personalSamplesUsed,
    note: TEST_REPORT_NOTE,
  };
}

export function testReportFilename(savedAt: Date = new Date()): string {
  assertValidDate(savedAt);
  const stamp = savedAt.toISOString().replace(/[:.]/g, '-');
  return `ishara-test-${stamp}.json`;
}
