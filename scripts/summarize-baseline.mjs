#!/usr/bin/env node
/**
 * Summarise saved Ishara test-mode reports for a model-only baseline.
 *
 * Expected layout:
 *   baseline-reports/<participant-code>/<any-run-name>.json
 *
 * Each JSON file is a report saved from "Save result (.json)" in test mode.
 * Reports with personalSamplesUsed === true are rejected so accidental
 * Teach-my-hand runs never mix into the model-only baseline.
 */
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';

const LETTERS = [...'ABCDEFGHIKLMNOPQRSTUVWXY'];
const LETTER_SET = new Set(LETTERS);
const ABSENT = '–';
const REPORT_KIND = 'ishara-test-result';
const REPORT_SCHEMA_VERSION = 1;

function fail(message) {
  console.error(message);
  process.exit(1);
}

function listJsonFiles(directory) {
  const files = [];
  for (const name of readdirSync(directory).sort()) {
    const full = join(directory, name);
    if (statSync(full).isDirectory()) {
      files.push(...listJsonFiles(full));
    } else if (name.toLowerCase().endsWith('.json')) {
      files.push(full);
    }
  }
  return files;
}

function validateReport(raw, label) {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Error(`${label}: report must be a JSON object`);
  }
  if (raw.kind !== REPORT_KIND) {
    throw new Error(`${label}: kind must be "${REPORT_KIND}"`);
  }
  if (raw.schemaVersion !== REPORT_SCHEMA_VERSION) {
    throw new Error(`${label}: schemaVersion must be ${REPORT_SCHEMA_VERSION}`);
  }
  if (raw.total !== LETTERS.length) {
    throw new Error(`${label}: total must be ${LETTERS.length}`);
  }
  if (!Number.isInteger(raw.correct) || raw.correct < 0 || raw.correct > raw.total) {
    throw new Error(`${label}: correct must be an integer between 0 and ${raw.total}`);
  }
  if (typeof raw.personalSamplesUsed !== 'boolean') {
    throw new Error(`${label}: personalSamplesUsed must be true or false`);
  }
  if (raw.personalSamplesUsed) {
    throw new Error(
      `${label}: personal samples were enabled; this cannot be part of the model-only baseline`,
    );
  }
  if (!Array.isArray(raw.mistakes)) {
    throw new Error(`${label}: mistakes must be an array`);
  }
  if (raw.mistakes.length !== raw.total - raw.correct) {
    throw new Error(
      `${label}: mistakes length (${raw.mistakes.length}) must equal total - correct (${raw.total - raw.correct})`,
    );
  }

  const seen = new Set();
  const mistakes = [];
  for (const [index, mistake] of raw.mistakes.entries()) {
    if (typeof mistake !== 'object' || mistake === null || Array.isArray(mistake)) {
      throw new Error(`${label}: mistakes[${index}] must be an object`);
    }
    const { expected, got } = mistake;
    if (typeof expected !== 'string' || !LETTER_SET.has(expected)) {
      throw new Error(`${label}: mistakes[${index}].expected must be one of the 24 letters`);
    }
    if (seen.has(expected)) {
      throw new Error(`${label}: mistakes has duplicate expected letter ${expected}`);
    }
    if (typeof got !== 'string' || (got !== ABSENT && !LETTER_SET.has(got))) {
      throw new Error(
        `${label}: mistakes[${index}].got must be one of the 24 letters or ${ABSENT}`,
      );
    }
    if (got === expected) {
      throw new Error(`${label}: mistakes[${index}] has got === expected (${expected})`);
    }
    seen.add(expected);
    mistakes.push({ expected, got });
  }
  return { total: raw.total, correct: raw.correct, mistakes };
}

function emptyLetterStats() {
  return new Map(
    LETTERS.map((letter) => [letter, { correct: 0, missed: 0, got: new Map() }]),
  );
}

function tallyReport(report, letterStats) {
  const missedByExpected = new Map(
    report.mistakes.map((mistake) => [mistake.expected, mistake.got]),
  );
  for (const letter of LETTERS) {
    const stat = letterStats.get(letter);
    const got = missedByExpected.get(letter);
    if (got === undefined) {
      stat.correct += 1;
      continue;
    }
    stat.missed += 1;
    stat.got.set(got, (stat.got.get(got) ?? 0) + 1);
  }
}

function percent(part, whole) {
  if (whole === 0) return 'n/a';
  return `${((part / whole) * 100).toFixed(1)}%`;
}

function markdownTable(rows) {
  return rows.join('\n');
}

function main() {
  const root = resolve(process.argv[2] ?? 'baseline-reports');
  let participants;
  try {
    participants = readdirSync(root)
      .filter((name) => statSync(join(root, name)).isDirectory())
      .sort();
  } catch (cause) {
    fail(`Could not read baseline folder "${root}": ${cause.message}`);
  }
  if (participants.length === 0) {
    fail(
      `No participant folders found in "${root}". Save reports as ${root}/<participant-code>/<run>.json.`,
    );
  }

  const perParticipant = [];
  const overallLetters = emptyLetterStats();
  const errors = [];

  for (const participant of participants) {
    const directory = join(root, participant);
    const files = listJsonFiles(directory);
    if (files.length === 0) {
      fail(`Participant folder "${participant}" has no .json reports.`);
    }
    let runs = 0;
    let trials = 0;
    let correct = 0;
    for (const file of files) {
      const label = relative(root, file);
      try {
        const raw = JSON.parse(readFileSync(file, 'utf8'));
        const report = validateReport(raw, label);
        runs += 1;
        trials += report.total;
        correct += report.correct;
        tallyReport(report, overallLetters);
      } catch (cause) {
        errors.push(cause.message);
      }
    }
    perParticipant.push({ participant, runs, trials, correct });
  }

  if (errors.length > 0) {
    fail(`Invalid baseline reports:\n- ${errors.join('\n- ')}`);
  }

  const totalRuns = perParticipant.reduce((sum, row) => sum + row.runs, 0);
  const totalTrials = perParticipant.reduce((sum, row) => sum + row.trials, 0);
  const totalCorrect = perParticipant.reduce((sum, row) => sum + row.correct, 0);

  const participantRows = [
    '| Participant | Runs | Letter trials | Correct | Accuracy |',
    '| --- | ---: | ---: | ---: | ---: |',
    ...perParticipant.map(
      (row) =>
        `| ${row.participant.replaceAll('|', '\\|')} | ${row.runs} | ${row.trials} | ${row.correct} | ${percent(row.correct, row.trials)} |`,
    ),
  ];

  const letterRows = [
    '| Letter | Correct | Missed | Wrong answers seen |',
    '| --- | ---: | ---: | --- |',
    ...LETTERS.map((letter) => {
      const stat = overallLetters.get(letter);
      const wrong =
        stat.missed === 0
          ? '–'
          : [...stat.got.entries()]
              .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
              .map(([got, count]) => `${got} ×${count}`)
              .join(', ');
      return `| ${letter} | ${stat.correct} | ${stat.missed} | ${wrong} |`;
    }),
  ];

  const lines = [
    '# Ishara model-only baseline summary',
    '',
    `**People:** ${perParticipant.length} · **Runs:** ${totalRuns} · **Letter trials:** ${totalTrials} · **Correct:** ${totalCorrect}/${totalTrials} (${percent(totalCorrect, totalTrials)})`,
    '',
    'Personal samples were off in every report. Test mode was used (24 letters per run, majority of the final second).',
    '',
    '## Per participant',
    '',
    ...participantRows,
    '',
    '## Per-letter confusion',
    '',
    ...letterRows,
    '',
    '## Reporting notes',
    '',
    '- These scores cover only the people and runs in this summary; they are not a general accuracy claim.',
    '- Correctness has not been verified by an ASL-fluent reviewer, and the training dataset has no documented signer split.',
    '- State the number of people, the number of runs/trials and that personal samples were off whenever these figures are quoted.',
  ];

  console.log(markdownTable(lines));
}

main();
