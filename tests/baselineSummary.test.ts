import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const SCRIPT = resolve(ROOT, 'scripts/summarize-baseline.mjs');

const tempDirs: string[] = [];

function makeBaselineDir(): string {
  const directory = mkdtempSync(join(tmpdir(), 'ishara-baseline-'));
  tempDirs.push(directory);
  return directory;
}

function writeReport(
  root: string,
  participant: string,
  filename: string,
  report: unknown,
): void {
  const folder = join(root, participant);
  mkdirSync(folder, { recursive: true });
  writeFileSync(join(folder, filename), JSON.stringify(report, null, 2), 'utf8');
}

function report(
  correct: number,
  mistakes: Array<{ expected: string; got: string }>,
  extra: Record<string, unknown> = {},
) {
  return {
    kind: 'ishara-test-result',
    schemaVersion: 1,
    savedAt: '2026-12-25T15:30:00.000Z',
    total: 24,
    correct,
    mistakes,
    personalSamplesUsed: false,
    note: 'single run',
    ...extra,
  };
}

function runSummary(directory: string) {
  return spawnSync(process.execPath, [SCRIPT, directory], {
    encoding: 'utf8',
    cwd: ROOT,
  });
}

afterEach(() => {
  for (const directory of tempDirs.splice(0)) {
    rmSync(directory, { recursive: true, force: true });
  }
});

describe('baseline summary script', () => {
  it('summarises people, runs, trials, accuracy and per-letter confusion', () => {
    const root = makeBaselineDir();
    writeReport(root, 'P1', 'run-1.json', report(22, [
      { expected: 'A', got: 'C' },
      { expected: 'B', got: '–' },
    ]));
    writeReport(root, 'P1', 'run-2.json', report(23, [{ expected: 'A', got: 'B' }]));
    writeReport(root, 'P2', 'run-1.json', report(23, [{ expected: 'C', got: 'A' }]));

    const result = runSummary(root);
    expect(result.status).toBe(0);
    expect(result.stderr).toBe('');
    expect(result.stdout).toContain('**People:** 2');
    expect(result.stdout).toContain('**Runs:** 3');
    expect(result.stdout).toContain('**Letter trials:** 72');
    expect(result.stdout).toContain('**Correct:** 68/72 (94.4%)');
    expect(result.stdout).toContain('| P1 | 2 | 48 | 45 | 93.8% |');
    expect(result.stdout).toContain('| P2 | 1 | 24 | 23 | 95.8% |');
    expect(result.stdout).toContain('| A | 1 | 2 | B ×1, C ×1 |');
    expect(result.stdout).toContain('| B | 2 | 1 | – ×1 |');
    expect(result.stdout).toContain('| C | 2 | 1 | A ×1 |');
    expect(result.stdout).toContain('Personal samples were off in every report.');
    expect(result.stdout).toContain('not been verified by an ASL-fluent reviewer');
  });

  it('rejects reports where personal samples were used', () => {
    const root = makeBaselineDir();
    writeReport(root, 'P1', 'run-1.json', report(24, [], { personalSamplesUsed: true }));

    const result = runSummary(root);
    expect(result.status).toBe(1);
    expect(result.stderr).toContain('personal samples were enabled');
    expect(result.stderr).toContain('model-only baseline');
  });

  it('rejects malformed or inconsistent reports', () => {
    const root = makeBaselineDir();
    writeReport(root, 'P1', 'bad-kind.json', report(24, [], { kind: 'wrong' }));
    writeReport(root, 'P1', 'bad-count.json', report(22, []));
    writeReport(root, 'P1', 'bad-letter.json', report(23, [{ expected: 'J', got: 'A' }]));
    writeReport(root, 'P1', 'same-letter.json', report(23, [{ expected: 'A', got: 'A' }]));
    writeReport(root, 'P1', 'dup.json', report(22, [
      { expected: 'A', got: 'B' },
      { expected: 'A', got: 'C' },
    ]));
    writeReport(root, 'P1', 'not-json.json', null);
    writeFileSync(join(root, 'P1', 'broken.json'), '{not json', 'utf8');

    const result = runSummary(root);
    expect(result.status).toBe(1);
    expect(result.stderr).toContain('Invalid baseline reports:');
    expect(result.stderr).toContain('kind must be');
    expect(result.stderr).toContain('mistakes length');
    expect(result.stderr).toContain('expected must be one of the 24 letters');
    expect(result.stderr).toContain('got === expected');
    expect(result.stderr).toContain('duplicate expected letter A');
    expect(result.stderr).toContain('report must be a JSON object');
    expect(result.stdout).toBe('');
  });

  it('explains an empty or missing baseline folder', () => {
    const root = makeBaselineDir();
    const empty = runSummary(root);
    expect(empty.status).toBe(1);
    expect(empty.stderr).toContain('No participant folders found');

    const missing = runSummary(join(root, 'does-not-exist'));
    expect(missing.status).toBe(1);
    expect(missing.stderr).toContain('Could not read baseline folder');

    mkdirSync(join(root, 'P1'), { recursive: true });
    const noFiles = runSummary(root);
    expect(noFiles.status).toBe(1);
    expect(noFiles.stderr).toContain('has no .json reports');
  });
});
