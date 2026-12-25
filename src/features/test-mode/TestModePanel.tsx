import { formatTestResult, type TestResult } from '../../recognition/testMode';

export type TestRunView = {
  letter: string;
  position: number;
  total: number;
  secondsLeft: number;
  personalSamplesUsed: boolean;
};

export type TestModePanelProps = {
  /** Camera active with model and tracker ready. */
  canStart: boolean;
  running: TestRunView | null;
  result: TestResult | null;
  reportMessage: string | null;
  usePersonalSamples: boolean;
  personalSamplesAvailable: boolean;
  onTogglePersonalSamples: (checked: boolean) => void;
  onStart: () => void;
  onSave: () => void;
};

export default function TestModePanel({
  canStart,
  running,
  result,
  reportMessage,
  usePersonalSamples,
  personalSamplesAvailable,
  onTogglePersonalSamples,
  onStart,
  onSave,
}: TestModePanelProps) {
  const personalEnabled = usePersonalSamples && personalSamplesAvailable;

  return (
    <section className="mode-panel" aria-labelledby="test-mode-heading">
      <h3 id="test-mode-heading">Check accuracy (test mode)</h3>
      <p className="mode-help">
        All 24 letters appear once in random order, 4 seconds each. The majority
        letter seen in the final second is the answer. Start the camera first;
        text recognition pauses while a test runs.
      </p>

      <label className="mode-check">
        <input
          type="checkbox"
          checked={personalEnabled}
          onChange={(event) => onTogglePersonalSamples(event.target.checked)}
          disabled={running !== null || !personalSamplesAvailable}
        />
        <span>Use my taught samples in this test (off by default)</span>
      </label>
      <p className="mode-hint">
        {personalSamplesAvailable
          ? 'Leave this unticked to test the model alone. The result always states whether taught samples were used.'
          : 'No taught samples yet, so tests run on the model alone. Teach your hand below to add them.'}
      </p>

      <div className="text-controls">
        <button type="button" onClick={onStart} disabled={!canStart || running !== null}>
          Test me on all 24 letters
        </button>
      </div>

      {running !== null && (
        <div className="test-run" aria-live="polite">
          <p className="test-prompt">
            Show {running.letter} ({running.position}/{running.total}) –{' '}
            {running.secondsLeft}
          </p>
          <p className="mode-hint">
            {running.personalSamplesUsed
              ? 'This test is using your taught samples.'
              : 'Personal samples off for this test (model only).'}
          </p>
        </div>
      )}

      {result !== null && (
        <div className="test-result" aria-live="polite">
          <p>{formatTestResult(result)}</p>
          <p className="mode-hint">
            Single-run test score from this session, not an accuracy measurement
            on other people.
          </p>
          <div className="text-controls">
            <button type="button" onClick={onSave}>
              Save result (.json)
            </button>
          </div>
          {reportMessage !== null && <p className="mode-hint">{reportMessage}</p>}
        </div>
      )}
    </section>
  );
}
