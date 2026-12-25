import { useCallback, useEffect, useRef, useState } from 'react';
import { useCamera } from '../../camera/useCamera';
import { useHandTracker, type HandFrame } from '../../camera/useHandTracker';
import {
  appendSpace,
  averagedLetter,
  clearText,
  createDecoderState,
  deleteLastCharacter,
  pushProbabilityFrame,
  resetDecoder,
  step,
  type DecoderState,
} from '../../recognition/decoder';
import { predict } from '../../recognition/mlp';
import { normalise } from '../../recognition/normalise';
import {
  blendPersonalSamples,
  PERSONAL_SAMPLE_COUNT,
  type PersonalSample,
} from '../../recognition/personal';
import {
  advanceTest,
  createTestSession,
  currentTestLetter,
  secondsRemaining,
  type TestResult,
  type TestSession,
} from '../../recognition/testMode';
import { LETTER_CLASSES, type LetterModel } from '../../recognition/types';
import TeachMyHandPanel, { type TeachView } from '../test-mode/TeachMyHandPanel';
import TestModePanel, { type TestRunView } from '../test-mode/TestModePanel';
import { downloadTextFile } from '../test-mode/download';
import { buildTestReport, testReportFilename } from '../test-mode/testReport';
import { usePersonalSamples } from '../test-mode/usePersonalSamples';
import { useLetterModel } from './useLetterModel';
import { useSpeechOutput } from './useSpeechOutput';

type DecoderDisplay = {
  text: string;
  letter: string | null;
  confidencePercent: number | null;
  progressPercent: number;
};

type TeachSession = {
  letter: string;
  startAtMs: number;
  samples: PersonalSample[];
};

const EMPTY_DISPLAY: DecoderDisplay = {
  text: '',
  letter: null,
  confidencePercent: null,
  progressPercent: 0,
};

/** Prototype waits 3 s before recording personal samples. */
const TEACH_DELAY_MS = 3000;

function sameDisplay(a: DecoderDisplay, b: DecoderDisplay): boolean {
  return (
    a.text === b.text &&
    a.letter === b.letter &&
    a.confidencePercent === b.confidencePercent &&
    a.progressPercent === b.progressPercent
  );
}

function sameTeachView(a: TeachView, b: TeachView): boolean {
  return (
    a.letter === b.letter &&
    a.phase === b.phase &&
    a.secondsLeft === b.secondsLeft &&
    a.recorded === b.recorded &&
    a.total === b.total
  );
}

function sameTestRun(a: TestRunView, b: TestRunView): boolean {
  return (
    a.letter === b.letter &&
    a.position === b.position &&
    a.total === b.total &&
    a.secondsLeft === b.secondsLeft &&
    a.personalSamplesUsed === b.personalSamplesUsed
  );
}

export default function SignToText() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const camera = useCamera(videoRef);
  const letterModel = useLetterModel();
  const { samples, samplesRef, taught, storageError, saveLetter, forgetAll } =
    usePersonalSamples();
  const speech = useSpeechOutput();

  // React state holds only values that are displayed; per-frame decoder,
  // smoothing, teaching and test session state lives in refs below.
  const [display, setDisplay] = useState<DecoderDisplay>(EMPTY_DISPLAY);
  const [notice, setNotice] = useState<string | null>(null);
  const [teachView, setTeachView] = useState<TeachView | null>(null);
  const [teachMessage, setTeachMessage] = useState<string | null>(null);
  const [selectedTeachLetter, setSelectedTeachLetter] = useState<string>(
    LETTER_CLASSES[0] ?? 'A',
  );
  const [testRunView, setTestRunView] = useState<TestRunView | null>(null);
  const [testResult, setTestResult] = useState<TestResult | null>(null);
  const [testReportMessage, setTestReportMessage] = useState<string | null>(null);
  // Personal samples are opt-in for test mode and off by default.
  const [usePersonalInTest, setUsePersonalInTest] = useState(false);

  const displayRef = useRef<DecoderDisplay>(EMPTY_DISPLAY);
  const decoderRef = useRef<DecoderState>(createDecoderState());
  const modelRef = useRef<LetterModel | null>(null);
  const teachRef = useRef<TeachSession | null>(null);
  const testRef = useRef<TestSession | null>(null);
  const modeHistoryRef = useRef<number[][]>([]);
  const teachViewRef = useRef<TeachView | null>(null);
  const testRunViewRef = useRef<TestRunView | null>(null);

  useEffect(() => {
    modelRef.current = letterModel.model;
  }, [letterModel.model]);

  const publishDisplay = useCallback((next: DecoderDisplay) => {
    if (sameDisplay(displayRef.current, next)) return;
    displayRef.current = next;
    setDisplay(next);
  }, []);

  const publishTeachView = useCallback((next: TeachView | null) => {
    const previous = teachViewRef.current;
    if (previous === next) return;
    if (previous !== null && next !== null && sameTeachView(previous, next)) return;
    teachViewRef.current = next;
    setTeachView(next);
  }, []);

  const publishTestRun = useCallback((next: TestRunView | null) => {
    const previous = testRunViewRef.current;
    if (previous === next) return;
    if (previous !== null && next !== null && sameTestRun(previous, next)) return;
    testRunViewRef.current = next;
    setTestRunView(next);
  }, []);

  const publishObservation = useCallback(
    (letter: string | null, confidence: number | null) => {
      publishDisplay({
        text: displayRef.current.text,
        letter,
        confidencePercent:
          confidence === null ? null : Math.round(confidence * 100),
        progressPercent: 0,
      });
    },
    [publishDisplay],
  );

  const resetPerFrameState = useCallback(() => {
    decoderRef.current = resetDecoder(decoderRef.current);
    publishDisplay({
      text: decoderRef.current.text,
      letter: null,
      confidencePercent: null,
      progressPercent: 0,
    });
  }, [publishDisplay]);

  const cancelActivities = useCallback(() => {
    teachRef.current = null;
    testRef.current = null;
    modeHistoryRef.current = [];
    publishTeachView(null);
    publishTestRun(null);
  }, [publishTeachView, publishTestRun]);

  const completeTeach = useCallback(
    (session: TeachSession) => {
      teachRef.current = null;
      modeHistoryRef.current = [];
      publishTeachView(null);
      const finished = session.samples.slice(0, PERSONAL_SAMPLE_COUNT);
      const saved = saveLetter(session.letter, finished);
      setTeachMessage(
        saved
          ? `Saved ${session.letter}: ${PERSONAL_SAMPLE_COUNT} samples stored in this browser.`
          : `Recorded ${session.letter}: ${PERSONAL_SAMPLE_COUNT} samples for this page only.`,
      );
      resetPerFrameState();
    },
    [publishTeachView, resetPerFrameState, saveLetter],
  );

  const completeTest = useCallback(
    (finished: TestSession) => {
      if (finished.result === null) return;
      testRef.current = null;
      modeHistoryRef.current = [];
      publishTestRun(null);
      setTestResult(finished.result);
      setTestReportMessage(null);
      resetPerFrameState();
    },
    [publishTestRun, resetPerFrameState],
  );

  const handleFrame = useCallback(
    (frame: HandFrame) => {
      const model = modelRef.current;
      const teach = teachRef.current;
      const test = testRef.current;

      let features: Float32Array | null = null;
      let rawProbs: number[] | null = null;
      if (frame.landmarks !== null && model !== null) {
        const aspect = frame.videoWidth / frame.videoHeight;
        features = normalise(frame.landmarks, aspect);
        if (features !== null) rawProbs = predict(model, features);
      }

      if (teach !== null) {
        if (features !== null && rawProbs !== null) {
          const probs = blendPersonalSamples(rawProbs, features, samplesRef.current);
          modeHistoryRef.current = pushProbabilityFrame(modeHistoryRef.current, probs);
          const smoothed = averagedLetter(modeHistoryRef.current);
          publishObservation(smoothed?.letter ?? null, smoothed?.confidence ?? null);
        } else {
          modeHistoryRef.current = [];
          publishObservation(null, null);
        }

        if (frame.nowMs < teach.startAtMs) {
          publishTeachView({
            letter: teach.letter,
            phase: 'countdown',
            secondsLeft: Math.max(
              0,
              Math.ceil((teach.startAtMs - frame.nowMs) / 1000),
            ),
            recorded: 0,
            total: PERSONAL_SAMPLE_COUNT,
          });
          return;
        }

        if (features !== null) {
          teach.samples.push({
            letter: teach.letter,
            features: Array.from(features),
          });
          if (teach.samples.length >= PERSONAL_SAMPLE_COUNT) {
            completeTeach(teach);
            return;
          }
        }
        publishTeachView({
          letter: teach.letter,
          phase: 'recording',
          secondsLeft: null,
          recorded: teach.samples.length,
          total: PERSONAL_SAMPLE_COUNT,
        });
        return;
      }

      if (test !== null) {
        let observed: string | null = null;
        if (features !== null && rawProbs !== null) {
          const probs = test.personalSamplesUsed
            ? blendPersonalSamples(rawProbs, features, samplesRef.current)
            : rawProbs;
          modeHistoryRef.current = pushProbabilityFrame(modeHistoryRef.current, probs);
          const smoothed = averagedLetter(modeHistoryRef.current);
          if (smoothed !== null) {
            observed = smoothed.letter;
            publishObservation(smoothed.letter, smoothed.confidence);
          } else {
            publishObservation(null, null);
          }
        } else {
          modeHistoryRef.current = [];
          publishObservation(null, null);
        }

        const next = advanceTest(test, frame.nowMs, observed);
        if (next.result !== null) {
          completeTest(next);
          return;
        }
        testRef.current = next;
        const letter = currentTestLetter(next);
        if (letter !== null) {
          publishTestRun({
            letter,
            position: next.index + 1,
            total: next.order.length,
            secondsLeft: secondsRemaining(next.deadlineMs, frame.nowMs),
            personalSamplesUsed: next.personalSamplesUsed,
          });
        }
        return;
      }

      let probs: number[] | null = null;
      if (features !== null && rawProbs !== null) {
        probs = blendPersonalSamples(rawProbs, features, samplesRef.current);
      }

      const result = step(decoderRef.current, probs, frame.nowMs);
      decoderRef.current = result.state;

      publishDisplay({
        text: result.state.text,
        letter: result.letter,
        confidencePercent:
          result.letter === null ? null : Math.round(result.confidence * 100),
        progressPercent: Math.round(result.holdProgress * 100),
      });

      if (result.accepted !== undefined) {
        setNotice(result.accepted === ' ' ? 'Added space' : `Added ${result.accepted}`);
        if (result.accepted !== ' ') speech.speak(result.accepted);
      }
    },
    [
      completeTeach,
      completeTest,
      publishDisplay,
      publishObservation,
      publishTeachView,
      publishTestRun,
      samplesRef,
      speech.speak,
    ],
  );

  const tracker = useHandTracker({
    videoRef,
    canvasRef,
    enabled: camera.isActive,
    onFrame: handleFrame,
  });

  const modelReady = letterModel.status === 'ready' && letterModel.model !== null;
  const trackerReady = tracker.status === 'ready';
  const canUseCamera = camera.isActive && modelReady && trackerReady;

  // Reset per-frame recognition when the camera becomes inactive or tracking
  // stops with an error. Completed test results and text are preserved.
  useEffect(() => {
    if (camera.isActive) return;
    cancelActivities();
    resetPerFrameState();
  }, [camera.isActive, cancelActivities, resetPerFrameState]);

  useEffect(() => {
    if (tracker.status !== 'error') return;
    cancelActivities();
    resetPerFrameState();
  }, [tracker.status, cancelActivities, resetPerFrameState]);

  const handleStart = () => {
    setNotice(null);
    void camera.start();
  };

  const handleStop = () => {
    setNotice(null);
    const wasTeaching = teachRef.current !== null;
    speech.cancel();
    camera.stop();
    cancelActivities();
    resetPerFrameState();
    if (wasTeaching) setTeachMessage('Recording cancelled.');
  };

  const applyTextEdit = (edit: (state: DecoderState) => DecoderState) => {
    decoderRef.current = edit(decoderRef.current);
    publishDisplay({
      ...displayRef.current,
      text: decoderRef.current.text,
    });
  };

  const handleStartTeach = () => {
    if (!canUseCamera) return;
    speech.cancel();
    cancelActivities();
    resetPerFrameState();
    setNotice(null);
    setTeachMessage(null);
    const letter = selectedTeachLetter;
    teachRef.current = {
      letter,
      startAtMs: performance.now() + TEACH_DELAY_MS,
      samples: [],
    };
    publishTeachView({
      letter,
      phase: 'countdown',
      secondsLeft: Math.ceil(TEACH_DELAY_MS / 1000),
      recorded: 0,
      total: PERSONAL_SAMPLE_COUNT,
    });
  };

  const handleCancelTeach = () => {
    if (teachRef.current === null) return;
    teachRef.current = null;
    modeHistoryRef.current = [];
    publishTeachView(null);
    setTeachMessage('Recording cancelled.');
    resetPerFrameState();
  };

  const handleForget = () => {
    if (teachRef.current !== null || testRef.current !== null) return;
    const cleared = forgetAll();
    setUsePersonalInTest(false);
    setTeachMessage(
      cleared
        ? 'Personal samples cleared from this browser.'
        : 'Personal samples cleared for this page only.',
    );
  };

  const handleStartTest = () => {
    if (!canUseCamera || testRef.current !== null) return;
    speech.cancel();
    cancelActivities();
    resetPerFrameState();
    setNotice(null);
    setTeachMessage(null);
    setTestResult(null);
    setTestReportMessage(null);
    const nowMs = performance.now();
    const session = createTestSession({
      nowMs,
      personalSamplesUsed: usePersonalInTest && samplesRef.current.length > 0,
    });
    testRef.current = session;
    const letter = currentTestLetter(session);
    if (letter !== null) {
      publishTestRun({
        letter,
        position: 1,
        total: session.order.length,
        secondsLeft: secondsRemaining(session.deadlineMs, nowMs),
        personalSamplesUsed: session.personalSamplesUsed,
      });
    }
  };

  const handleSaveResult = () => {
    if (testResult === null) return;
    const savedAt = new Date();
    const report = buildTestReport(testResult, savedAt);
    const filename = testReportFilename(savedAt);
    const saved = downloadTextFile(filename, JSON.stringify(report, null, 2));
    setTestReportMessage(
      saved ? `Saved ${filename}.` : 'Could not save the result file in this browser.',
    );
  };

  const canStart =
    modelReady &&
    trackerReady &&
    camera.status !== 'requesting' &&
    camera.status !== 'active';
  const canStop = camera.isActive || camera.status === 'requesting';

  const errors: string[] = [];
  if (letterModel.error !== null) errors.push(letterModel.error);
  if (tracker.error !== null) errors.push(tracker.error.message);
  if (camera.error !== null) errors.push(camera.error.message);

  let statusText: string;
  if (letterModel.status === 'loading' && tracker.status === 'loading') {
    statusText = 'Loading letter model and hand tracking…';
  } else if (letterModel.status === 'loading') {
    statusText = 'Loading letter model…';
  } else if (tracker.status === 'loading') {
    statusText = 'Loading hand tracking…';
  } else if (letterModel.status === 'error') {
    statusText = 'Letter model is unavailable.';
  } else if (tracker.status === 'error') {
    statusText = 'Hand tracking is unavailable.';
  } else if (camera.status === 'requesting') {
    statusText = 'Asking for camera…';
  } else if (camera.status === 'error') {
    statusText = 'Camera could not be started.';
  } else if (!camera.isActive) {
    statusText = 'Ready. Press Start camera.';
  } else if (teachView !== null) {
    statusText = 'Teach mode: text recognition is paused.';
  } else if (testRunView !== null) {
    statusText = 'Test mode: text recognition is paused.';
  } else if (notice !== null) {
    statusText = notice;
  } else {
    statusText = 'Hold a letter until the green bar fills.';
  }

  return (
    <section className="shell__card" aria-labelledby="sign-to-text-heading">
      <h2 id="sign-to-text-heading">Sign to text</h2>
      <p className="camera-help">
        Hold one letter at 70% confidence or more until the bar fills to add it
        once; a repeated letter needs a change of hand shape. No hand for 1.2 s
        adds a space. The frozen 24-letter model (no J or Z) runs on this device.
        Turn on Speak aloud to hear each added letter.
      </p>

      <div className="camera-stage">
        <div className="camera-stage__mirror">
          <video
            ref={videoRef}
            className="camera-stage__video"
            muted
            playsInline
            autoPlay
            aria-hidden="true"
          />
          <canvas
            ref={canvasRef}
            className="camera-stage__canvas"
            role="img"
            aria-label="Mirrored camera preview"
          />
        </div>
        {!camera.isActive && <p className="camera-stage__placeholder">Camera preview</p>}
      </div>

      <div className="camera-controls">
        <button type="button" onClick={handleStart} disabled={!canStart}>
          Start camera
        </button>
        <button type="button" onClick={handleStop} disabled={!canStop}>
          Stop camera
        </button>
        {letterModel.status === 'error' && (
          <button type="button" onClick={letterModel.retry}>
            Retry loading letter model
          </button>
        )}
        {tracker.status === 'error' && (
          <button type="button" onClick={tracker.retry}>
            Retry loading hand tracking
          </button>
        )}
      </div>

      <p className="camera-status" role="status">
        {statusText}
      </p>
      {errors.map((message, index) => (
        <p className="camera-error" role="alert" key={`${index}-${message}`}>
          {message}
        </p>
      ))}

      <div className="decoder-output">
        <span className="decoder-letter" aria-label="Current letter">
          {display.letter ?? '–'}
        </span>
        <span className="decoder-confidence">
          {display.confidencePercent === null ? 'no hand' : `${display.confidencePercent}%`}
        </span>
      </div>

      <div
        className="decoder-bar"
        role="progressbar"
        aria-label="Letter hold progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={display.progressPercent}
      >
        <div
          className="decoder-bar__fill"
          style={{ width: `${display.progressPercent}%` }}
        />
      </div>

      <div className="decoder-text" aria-live="polite" aria-label="Recognised text">
        {display.text}
      </div>

      <div className="text-controls">
        <button type="button" onClick={() => applyTextEdit(deleteLastCharacter)}>
          ⌫ Delete
        </button>
        <button type="button" onClick={() => applyTextEdit(appendSpace)}>
          Space
        </button>
        <button type="button" onClick={() => applyTextEdit(clearText)}>
          Clear
        </button>
        <button
          type="button"
          onClick={speech.toggle}
          disabled={!speech.supported}
          aria-pressed={speech.enabled}
          title={
            speech.supported
              ? 'Read each added letter aloud using this browser’s voice'
              : 'Speech output is not supported in this browser'
          }
        >
          {speech.enabled ? 'Speak aloud: on' : 'Speak aloud: off'}
        </button>
      </div>

      <TestModePanel
        canStart={canUseCamera}
        running={testRunView}
        result={testResult}
        reportMessage={testReportMessage}
        usePersonalSamples={usePersonalInTest}
        personalSamplesAvailable={samples.length > 0}
        onTogglePersonalSamples={setUsePersonalInTest}
        onStart={handleStartTest}
        onSave={handleSaveResult}
      />

      <TeachMyHandPanel
        canStart={canUseCamera}
        letters={LETTER_CLASSES}
        selectedLetter={selectedTeachLetter}
        onSelectLetter={setSelectedTeachLetter}
        view={teachView}
        message={teachMessage}
        storageError={storageError}
        taught={taught}
        lockSamples={testRunView !== null}
        onStart={handleStartTeach}
        onCancel={handleCancelTeach}
        onForget={handleForget}
      />
    </section>
  );
}
