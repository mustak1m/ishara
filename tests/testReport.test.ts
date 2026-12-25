import { describe, expect, it } from 'vitest';
import { downloadTextFile } from '../src/features/test-mode/download';
import {
  buildTestReport,
  TEST_REPORT_NOTE,
  testReportFilename,
} from '../src/features/test-mode/testReport';
import type { TestResult } from '../src/recognition/testMode';

const savedAt = new Date('2026-12-25T15:30:00.000Z');

const result: TestResult = {
  total: 24,
  correct: 22,
  mistakes: [
    { expected: 'A', got: 'C' },
    { expected: 'B', got: '–' },
  ],
  personalSamplesUsed: false,
};

describe('test report builder', () => {
  it('builds a saveable score and mistakes report without personal sample data', () => {
    const report = buildTestReport(result, savedAt);

    expect(report).toEqual({
      kind: 'ishara-test-result',
      schemaVersion: 1,
      savedAt: '2026-12-25T15:30:00.000Z',
      total: 24,
      correct: 22,
      mistakes: [
        { expected: 'A', got: 'C' },
        { expected: 'B', got: '–' },
      ],
      personalSamplesUsed: false,
      note: TEST_REPORT_NOTE,
    });
    expect(Object.keys(report).sort()).toEqual(
      [
        'correct',
        'kind',
        'mistakes',
        'note',
        'personalSamplesUsed',
        'savedAt',
        'schemaVersion',
        'total',
      ].sort(),
    );
    expect(TEST_REPORT_NOTE).toContain('Not an accuracy measurement');
    expect(TEST_REPORT_NOTE).toContain('not been verified by an ASL-fluent reviewer');
    expect(TEST_REPORT_NOTE).toContain('Personal sample data is not included');
  });

  it('records when personal samples were used', () => {
    const report = buildTestReport({ ...result, personalSamplesUsed: true }, savedAt);
    expect(report.personalSamplesUsed).toBe(true);
  });

  it('copies mistakes so later edits to the result do not change the report', () => {
    const mutable: TestResult = {
      ...result,
      mistakes: result.mistakes.map((mistake) => ({ ...mistake })),
    };
    const report = buildTestReport(mutable, savedAt);
    mutable.mistakes[0]!.got = 'Z';
    mutable.mistakes.push({ expected: 'C', got: 'A' });
    expect(report.mistakes).toEqual([
      { expected: 'A', got: 'C' },
      { expected: 'B', got: '–' },
    ]);
  });

  it('round-trips through JSON', () => {
    const report = buildTestReport(result, savedAt);
    expect(JSON.parse(JSON.stringify(report))).toEqual(report);
  });

  it('rejects invalid dates', () => {
    expect(() => buildTestReport(result, new Date('nope'))).toThrow(/savedAt must be a valid date/);
  });
});

describe('test report filename', () => {
  it('uses a filesystem-safe UTC timestamp', () => {
    expect(testReportFilename(savedAt)).toBe('ishara-test-2026-12-25T15-30-00-000Z.json');
    expect(testReportFilename(savedAt)).not.toContain(':');
    expect(testReportFilename(savedAt)).not.toContain('.000Z.json');
  });

  it('rejects invalid dates', () => {
    expect(() => testReportFilename(new Date(Number.NaN))).toThrow(/savedAt must be a valid date/);
  });
});

describe('downloadTextFile', () => {
  it('returns false without throwing in a non-browser environment', () => {
    expect(downloadTextFile('result.json', '{}')).toBe(false);
  });
});
