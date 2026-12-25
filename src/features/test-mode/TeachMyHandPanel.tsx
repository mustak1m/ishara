export type TeachView = {
  letter: string;
  phase: 'countdown' | 'recording';
  secondsLeft: number | null;
  recorded: number;
  total: number;
};

export type TeachMyHandPanelProps = {
  /** Camera active with model and tracker ready. */
  canStart: boolean;
  letters: readonly string[];
  selectedLetter: string;
  onSelectLetter: (letter: string) => void;
  view: TeachView | null;
  message: string | null;
  storageError: string | null;
  taught: readonly string[];
  /** True while a test is running so samples cannot change mid-test. */
  lockSamples: boolean;
  onStart: () => void;
  onCancel: () => void;
  onForget: () => void;
};

export default function TeachMyHandPanel({
  canStart,
  letters,
  selectedLetter,
  onSelectLetter,
  view,
  message,
  storageError,
  taught,
  lockSamples,
  onStart,
  onCancel,
  onForget,
}: TeachMyHandPanelProps) {
  const recording = view !== null;
  const percent =
    view === null || view.total <= 0
      ? 0
      : Math.round((view.recorded / view.total) * 100);

  return (
    <section className="mode-panel" aria-labelledby="teach-mode-heading">
      <h3 id="teach-mode-heading">Teach my hand</h3>
      <p className="mode-help">
        Only if a letter is often wrong. Pick a letter and hold its shape while
        40 samples are recorded; the nearest sample can nudge recognition toward
        that letter. This personalises the run without retraining or changing
        the frozen model. Samples stay in this browser and are never uploaded.
      </p>

      <div className="teach-controls">
        <label>
          Letter to teach
          <select
            value={selectedLetter}
            onChange={(event) => onSelectLetter(event.target.value)}
            disabled={recording}
          >
            {letters.map((letter) => (
              <option key={letter} value={letter}>
                {letter}
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={onStart} disabled={!canStart || recording}>
          Record this letter
        </button>
        {recording && (
          <button type="button" onClick={onCancel}>
            Cancel recording
          </button>
        )}
        <button type="button" onClick={onForget} disabled={recording || lockSamples}>
          Forget my samples
        </button>
      </div>

      {view !== null && (
        <div className="teach-run" aria-live="polite">
          <p className="test-prompt">
            {view.phase === 'countdown'
              ? `Make ${view.letter}. Recording in ${view.secondsLeft ?? 0}…`
              : `Recording ${view.letter}: ${view.recorded}/${view.total}. Move your hand a little.`}
          </p>
          {view.phase === 'recording' && (
            <div
              className="decoder-bar"
              role="progressbar"
              aria-label="Teaching sample progress"
              aria-valuemin={0}
              aria-valuemax={view.total}
              aria-valuenow={view.recorded}
            >
              <div className="decoder-bar__fill" style={{ width: `${percent}%` }} />
            </div>
          )}
        </div>
      )}

      {message !== null && <p className="mode-hint">{message}</p>}
      {storageError !== null && (
        <p className="camera-error" role="alert">
          {storageError}
        </p>
      )}
      <p className="mode-hint">
        {taught.length === 0
          ? 'No personal samples.'
          : `Taught letters: ${taught.join(' ')}`}
      </p>
    </section>
  );
}
