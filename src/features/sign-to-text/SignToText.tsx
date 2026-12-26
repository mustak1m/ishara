import { useCallback, useEffect, useRef, useState } from 'react';
import { useCamera } from '../../camera/useCamera';
import { useHandTracker, type HandFrame } from '../../camera/useHandTracker';
import {
  useHolisticTracker,
  type HolisticFrame,
} from '../../camera/useHolisticTracker';
import {
  appendSpace,
  clearText,
  createDecoderState,
  deleteLastCharacter,
  resetDecoder,
  step,
  type DecoderState,
} from '../../recognition/decoder';
import { predict } from '../../recognition/mlp';
import { normalise } from '../../recognition/normalise';
import type { LetterModel } from '../../recognition/types';
import {
  averageWordProbabilities,
  pushWordProbabilities,
  rankWordCandidates,
  appendWord,
} from '../../recognition/wordResults';
import {
  extractWordFrame,
  frameHasHand,
  prepareWordWindow,
} from '../../recognition/wordFeatures';
import { predictWord, type WordModel } from '../../recognition/wordModel';
import { WORD_CLASSES, wordLabel } from '../../recognition/wordTypes';
import { useLetterModel } from './useLetterModel';
import { useSpeechOutput } from './useSpeechOutput';
import { useWordModel } from './useWordModel';

type Mode = 'letters' | 'words';

type DecoderDisplay = {
  text: string;
  letter: string | null;
  confidencePercent: number | null;
  progressPercent: number;
};

type WordCandidateView = {
  word: string;
  confidencePercent: number;
};

type WordFrames = {
  timeMs: number;
  frame: Float32Array;
};

const EMPTY_DISPLAY: DecoderDisplay = {
  text: '',
  letter: null,
  confidencePercent: null,
  progressPercent: 0,
};

/** Rolling window and inference throttle for live word recognition. */
const WORD_WINDOW_MS = 2000;
const WORD_MIN_FRAMES = 8;
const WORD_INFER_INTERVAL_MS = 250;

function sameDisplay(a: DecoderDisplay, b: DecoderDisplay): boolean {
  return (
    a.text === b.text &&
    a.letter === b.letter &&
    a.confidencePercent === b.confidencePercent &&
    a.progressPercent === b.progressPercent
  );
}

function sameCandidates(
  a: readonly WordCandidateView[],
  b: readonly WordCandidateView[],
): boolean {
  if (a.length !== b.length) return false;
  return a.every(
    (candidate, index) =>
      candidate.word === b[index]?.word &&
      candidate.confidencePercent === b[index]?.confidencePercent,
  );
}

export default function SignToText() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const camera = useCamera(videoRef);
  const letterModel = useLetterModel();
  const wordModel = useWordModel();
  const speech = useSpeechOutput();

  const [mode, setMode] = useState<Mode>('letters');
  const [display, setDisplay] = useState<DecoderDisplay>(EMPTY_DISPLAY);
  const [wordCandidates, setWordCandidates] = useState<WordCandidateView[]>([]);
  const [notice, setNotice] = useState<string | null>(null);

  const displayRef = useRef<DecoderDisplay>(EMPTY_DISPLAY);
  const wordCandidatesRef = useRef<WordCandidateView[]>([]);
  const decoderRef = useRef<DecoderState>(createDecoderState());
  const letterModelRef = useRef<LetterModel | null>(null);
  const wordModelRef = useRef<WordModel | null>(null);
  const wordFramesRef = useRef<WordFrames[]>([]);
  const wordHistoryRef = useRef<number[][]>([]);
  const lastWordInferRef = useRef(0);

  useEffect(() => {
    letterModelRef.current = letterModel.model;
  }, [letterModel.model]);

  useEffect(() => {
    wordModelRef.current = wordModel.model;
  }, [wordModel.model]);

  const publishDisplay = useCallback((next: DecoderDisplay) => {
    if (sameDisplay(displayRef.current, next)) return;
    displayRef.current = next;
    setDisplay(next);
  }, []);

  const publishWordCandidates = useCallback(
    (next: WordCandidateView[]) => {
      if (sameCandidates(wordCandidatesRef.current, next)) return;
      wordCandidatesRef.current = next;
      setWordCandidates(next);
    },
    [],
  );

  const resetPerFrameState = useCallback(() => {
    decoderRef.current = resetDecoder(decoderRef.current);
    wordFramesRef.current = [];
    wordHistoryRef.current = [];
    lastWordInferRef.current = 0;
    publishDisplay({
      text: decoderRef.current.text,
      letter: null,
      confidencePercent: null,
      progressPercent: 0,
    });
  }, [publishDisplay]);

  const clearWordState = useCallback(() => {
    wordFramesRef.current = [];
    wordHistoryRef.current = [];
    publishWordCandidates([]);
  }, [publishWordCandidates]);

  const handleLetterFrame = useCallback(
    (frame: HandFrame) => {
      const model = letterModelRef.current;
      let probs: number[] | null = null;
      if (frame.landmarks !== null && model !== null) {
        const aspect = frame.videoWidth / frame.videoHeight;
        const features = normalise(frame.landmarks, aspect);
        if (features !== null) probs = predict(model, features);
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
        setNotice(
          result.accepted === ' ' ? 'Added space' : `Added ${result.accepted}`,
        );
        if (result.accepted !== ' ') speech.speak(result.accepted);
      }
    },
    [publishDisplay, speech.speak],
  );

  const handleWordFrame = useCallback(
    (frame: HolisticFrame) => {
      const model = wordModelRef.current;
      if (model === null) return;

      const raw = extractWordFrame({
        pose: frame.pose,
        leftHand: frame.leftHand,
        rightHand: frame.rightHand,
      });
      if (!frameHasHand(raw)) {
        wordFramesRef.current = [];
        wordHistoryRef.current = [];
        return;
      }

      const now = frame.nowMs;
      const frames = wordFramesRef.current;
      frames.push({ timeMs: now, frame: raw });
      const cutoff = now - WORD_WINDOW_MS;
      while (frames.length > 0 && (frames[0]?.timeMs ?? now) < cutoff) {
        frames.shift();
      }
      if (frames.length < WORD_MIN_FRAMES) return;
      if (now - lastWordInferRef.current < WORD_INFER_INTERVAL_MS) return;

      const features = prepareWordWindow(frames.map((entry) => entry.frame));
      if (features === null) return;

      let probabilities: number[];
      try {
        probabilities = predictWord(model, features);
      } catch {
        lastWordInferRef.current = performance.now();
        return;
      }
      // Throttle from completion so a slow device (this is pure JS) still gets
      // frames between inferences instead of blocking back-to-back.
      lastWordInferRef.current = performance.now();

      const history = pushWordProbabilities(wordHistoryRef.current, probabilities);
      wordHistoryRef.current = history;
      const averaged = averageWordProbabilities(history);
      if (averaged === null) return;

      publishWordCandidates(
        rankWordCandidates(averaged).map((candidate) => ({
          word: candidate.word,
          confidencePercent: Math.round(candidate.confidence * 100),
        })),
      );
    },
    [publishWordCandidates],
  );

  const handTracker = useHandTracker({
    videoRef,
    canvasRef,
    enabled: camera.isActive && mode === 'letters',
    load: mode === 'letters',
    onFrame: handleLetterFrame,
  });

  const holisticTracker = useHolisticTracker({
    videoRef,
    canvasRef,
    enabled: camera.isActive && mode === 'words' && wordModel.status === 'ready',
    load: mode === 'words',
    onFrame: handleWordFrame,
  });

  const activeTracker = mode === 'letters' ? handTracker : holisticTracker;
  const activeModelReady =
    mode === 'letters'
      ? letterModel.status === 'ready' && letterModel.model !== null
      : wordModel.status === 'ready' && wordModel.model !== null;
  const activeModelLoading =
    mode === 'letters'
      ? letterModel.status === 'loading'
      : wordModel.status === 'loading';
  const activeModelError =
    mode === 'letters' ? letterModel.error : wordModel.error;
  const trackerReady = activeTracker.status === 'ready';

  useEffect(() => {
    if (camera.isActive) return;
    resetPerFrameState();
    clearWordState();
  }, [camera.isActive, resetPerFrameState, clearWordState]);

  useEffect(() => {
    if (activeTracker.status !== 'error') return;
    resetPerFrameState();
    clearWordState();
  }, [activeTracker.status, resetPerFrameState, clearWordState]);

  const handleStart = () => {
    setNotice(null);
    void camera.start();
  };

  const handleStop = () => {
    setNotice(null);
    speech.cancel();
    camera.stop();
    resetPerFrameState();
    clearWordState();
  };

  const handleSelectMode = (next: Mode) => {
    if (next === mode) return;
    speech.cancel();
    setNotice(null);
    setMode(next);
    resetPerFrameState();
    clearWordState();
  };

  const applyTextEdit = (edit: (state: DecoderState) => DecoderState) => {
    decoderRef.current = edit(decoderRef.current);
    publishDisplay({
      ...displayRef.current,
      text: decoderRef.current.text,
    });
  };

  const handleAddWord = (word: string) => {
    const label = wordLabel(word);
    decoderRef.current = {
      ...decoderRef.current,
      text: appendWord(decoderRef.current.text, label),
    };
    publishDisplay({
      ...displayRef.current,
      text: decoderRef.current.text,
    });
    setNotice(`Added ${label}`);
    speech.speak(label);
    wordFramesRef.current = [];
    wordHistoryRef.current = [];
    publishWordCandidates([]);
  };

  const canStart =
    activeModelReady &&
    trackerReady &&
    camera.status !== 'requesting' &&
    camera.status !== 'active';
  const canStop = camera.isActive || camera.status === 'requesting';

  const errors: string[] = [];
  if (activeModelError !== null) errors.push(activeModelError);
  if (activeTracker.error !== null) errors.push(activeTracker.error.message);
  if (camera.error !== null) errors.push(camera.error.message);

  let statusText: string;
  if (activeModelLoading && activeTracker.status === 'loading') {
    statusText = 'Loading model and tracking…';
  } else if (activeModelLoading) {
    statusText = 'Loading model…';
  } else if (activeTracker.status === 'loading') {
    statusText = 'Loading tracking…';
  } else if (activeModelError !== null) {
    statusText = 'Model unavailable.';
  } else if (activeTracker.status === 'error') {
    statusText = 'Tracking unavailable.';
  } else if (camera.status === 'requesting') {
    statusText = 'Starting camera…';
  } else if (camera.status === 'error') {
    statusText = 'Camera unavailable.';
  } else if (!camera.isActive) {
    statusText = 'Ready. Press Start camera.';
  } else if (notice !== null) {
    statusText = notice;
  } else if (mode === 'letters') {
    statusText = 'Hold a letter steady.';
  } else {
    statusText = activeTracker.handPresent ? 'Sign a word.' : 'Show your hand.';
  }

  return (
    <section className="shell__card" aria-labelledby="sign-to-text-heading">
      <h2 id="sign-to-text-heading">Sign to text</h2>

      <div className="mode-switch" role="group" aria-label="Recognition mode">
        <button
          type="button"
          aria-pressed={mode === 'letters'}
          onClick={() => handleSelectMode('letters')}
        >
          Letters
        </button>
        <button
          type="button"
          aria-pressed={mode === 'words'}
          onClick={() => handleSelectMode('words')}
        >
          Words
        </button>
      </div>

      <div className="camera-stage">
        <div className="camera-stage__mirror">
          <video
            ref={videoRef}
            className="camera-stage__video"
            muted
            playsInline
            autoPlay
            aria-label="Mirrored camera preview"
          />
          <canvas ref={canvasRef} className="camera-stage__canvas" aria-hidden="true" />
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
        {activeModelError !== null && (
          <button
            type="button"
            onClick={mode === 'letters' ? letterModel.retry : wordModel.retry}
          >
            {mode === 'letters'
              ? 'Retry loading letter model'
              : 'Retry loading word model'}
          </button>
        )}
        {activeTracker.status === 'error' && (
          <button type="button" onClick={activeTracker.retry}>
            {mode === 'letters'
              ? 'Retry loading hand tracking'
              : 'Retry loading pose and hand tracking'}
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

      {mode === 'letters' ? (
        <>
          <div className="decoder-output">
            <span className="decoder-letter" aria-label="Current letter">
              {display.letter ?? '–'}
            </span>
            <span className="decoder-confidence">
              {display.confidencePercent === null
                ? 'no hand'
                : `${display.confidencePercent}%`}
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
        </>
      ) : (
        <div className="word-panel">
          {wordCandidates.length > 0 ? (
            <ul className="word-candidates" aria-label="Word candidates">
              {wordCandidates.map((candidate) => (
                <li key={candidate.word}>
                  <button
                    type="button"
                    onClick={() => handleAddWord(candidate.word)}
                  >
                    {wordLabel(candidate.word)}{' '}
                    <span className="word-confidence">
                      {candidate.confidencePercent}%
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="word-hint">Sign a word to see candidates.</p>
          )}
          <details className="word-vocabulary">
            <summary>{WORD_CLASSES.length} supported words</summary>
            <p>{WORD_CLASSES.map((word) => wordLabel(word)).join(', ')}</p>
          </details>
        </div>
      )}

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
              ? 'Read added text aloud using this browser’s voice'
              : 'Speech output is not supported in this browser'
          }
        >
          {speech.enabled ? 'Speak aloud: on' : 'Speak aloud: off'}
        </button>
      </div>
    </section>
  );
}
