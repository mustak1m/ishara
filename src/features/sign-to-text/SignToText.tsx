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
import { createJZCapturer } from '../../recognition/jzMatcher';
import { isOpenSpreadHand } from '../../recognition/handShape';
import { createLetterMotionGate } from '../../recognition/letterMotion';
import { predict } from '../../recognition/mlp';
import { normalise } from '../../recognition/normalise';
import type { LetterModel } from '../../recognition/types';
import {
  createWordCaptureState,
  stepWordCapture,
  type WordCaptureState,
} from '../../recognition/wordCapture';
import { extractSignFrame, prepareSignWindow } from '../../recognition/signFeatures';
import {
  frameHasHand,
} from '../../recognition/wordFeatures';
import {
  isLowConfidence,
  rankWordCandidates,
} from '../../recognition/wordResults';
import {
  appendSentenceWord,
  clearSentence,
  otherCandidates,
  selectSentenceAlternative,
  sentenceText,
  undoLastWord,
  type SentenceWord,
} from '../../recognition/wordSentence';
import { BANGLA } from '../../recognition/bangla';
import { wordLabel, type WordConfig } from '../../recognition/wordTypes';
import { useLetterModel } from './useLetterModel';
import { useSpeechOutput } from './useSpeechOutput';
import { WORD_MIN_ADD_CONFIDENCE, WORD_MIN_SIGN_FRAMES } from '../../recognition/wordSettings';
import { useWordModel } from './useWordModel';

type Mode = 'letters' | 'words';

type DecoderDisplay = {
  text: string;
  letter: string | null;
  confidencePercent: number | null;
  progressPercent: number;
};

const EMPTY_DISPLAY: DecoderDisplay = {
  text: '',
  letter: null,
  confidencePercent: null,
  progressPercent: 0,
};

function sameDisplay(a: DecoderDisplay, b: DecoderDisplay): boolean {
  return (
    a.text === b.text &&
    a.letter === b.letter &&
    a.confidencePercent === b.confidencePercent &&
    a.progressPercent === b.progressPercent
  );
}

function formatMetric(value: number | null, suffix = ''): string {
  return value === null ? '–' : `${value.toFixed(1)}${suffix}`;
}

function detailOf(cause: unknown): string {
  if (cause instanceof Error && cause.message.trim() !== '') return cause.message;
  if (typeof cause === 'string' && cause.trim() !== '') return cause;
  return 'unknown error';
}

export default function SignToText() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [mode, setMode] = useState<Mode>('letters');
  const [preloadWords, setPreloadWords] = useState(false);
  const camera = useCamera(videoRef);
  const letterModel = useLetterModel();
  const wordModel = useWordModel(preloadWords);
  const speech = useSpeechOutput();
  const [bangla, setBangla] = useState(() => {
    try {
      return localStorage.getItem('ishara-language') === 'bn';
    } catch {
      return false;
    }
  });
  const label = (word: string) => (bangla ? BANGLA[word] : undefined) ?? wordLabel(word);
  const chooseLanguage = (next: boolean) => {
    setBangla(next);
    try {
      localStorage.setItem('ishara-language', next ? 'bn' : 'en');
    } catch {
      // Storage can be blocked; the choice then lasts for this visit.
    }
  };

  const [display, setDisplay] = useState<DecoderDisplay>(EMPTY_DISPLAY);
  const [sentence, setSentence] = useState<SentenceWord[]>([]);
  const [openWordIndex, setOpenWordIndex] = useState<number | null>(null);
  const [modelTimeMs, setModelTimeMs] = useState<number | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const displayRef = useRef<DecoderDisplay>(EMPTY_DISPLAY);
  const decoderRef = useRef<DecoderState>(createDecoderState());
  const letterModelRef = useRef<LetterModel | null>(null);
  const wordConfigRef = useRef<WordConfig | null>(null);
  const wordPredictRef = useRef(wordModel.predict);
  const wordCaptureRef = useRef<WordCaptureState>(createWordCaptureState());
  const sentenceRef = useRef<SentenceWord[]>([]);
  const wordSessionRef = useRef(0);
  const [jzRef] = useState(() => ({ current: createJZCapturer() }));
  const [motionRef] = useState(() => ({ current: createLetterMotionGate() }));

  const resetJZ = useCallback(() => {
    jzRef.current.reset();
    motionRef.current.reset();
  }, [jzRef, motionRef]);

  useEffect(() => {
    letterModelRef.current = letterModel.model;
  }, [letterModel.model]);

  useEffect(() => {
    wordConfigRef.current = wordModel.config;
  }, [wordModel.config]);

  useEffect(() => {
    wordPredictRef.current = wordModel.predict;
  }, [wordModel.predict]);

  const publishDisplay = useCallback((next: DecoderDisplay) => {
    if (sameDisplay(displayRef.current, next)) return;
    displayRef.current = next;
    setDisplay(next);
  }, []);

  const publishSentence = useCallback((next: SentenceWord[]) => {
    if (next === sentenceRef.current) return;
    sentenceRef.current = next;
    setSentence(next);
  }, []);

  const resetPerFrameState = useCallback(() => {
    resetJZ();
    decoderRef.current = resetDecoder(decoderRef.current);
    publishDisplay({
      text: decoderRef.current.text,
      letter: null,
      confidencePercent: null,
      progressPercent: 0,
    });
  }, [publishDisplay, resetJZ]);

  const resetWordCapture = useCallback(() => {
    wordSessionRef.current += 1;
    wordCaptureRef.current = createWordCaptureState();
  }, []);

  const handleLetterFrame = useCallback(
    (frame: HandFrame) => {
      const model = letterModelRef.current;
      const aspect = frame.videoWidth / frame.videoHeight;
      const jz = jzRef.current.step({
        nowMs: frame.nowMs,
        landmarks: frame.landmarks,
        aspect,
      });
      const motion = motionRef.current.step({
        landmarks: frame.landmarks,
        aspect,
      });
      if (jz.letter !== null) {
        // Never rewrite earlier text: always add J/Z after whatever is there.
        decoderRef.current = {
          ...decoderRef.current,
          text: `${decoderRef.current.text}${jz.letter}`,
        };
        setNotice(`Added ${jz.letter}`);
        speech.speak(jz.letter);
      }

      // No static letters while a matched J/Z is still held; during a stroke
      // the motion gate below blocks static letters instead.
      if (jz.busy || jz.letter !== null) {
        decoderRef.current = resetDecoder(decoderRef.current);
        publishDisplay({
          text: decoderRef.current.text,
          letter: jz.letter,
          confidencePercent: null,
          progressPercent: 0,
        });
        return;
      }

      // Moving/spread hands must not lock a static letter. Skip the MLP too,
      // and reset only the hold (never the text or no-hand spacing). A J/Z
      // shape being traced counts as moving even when only the finger moves,
      // so a static D/I cannot be accepted mid-stroke and cancel the Z/J.
      const moving =
        frame.landmarks !== null && (motion.moving || jz.tracing);
      const rejected =
        frame.landmarks !== null && isOpenSpreadHand(frame.landmarks, aspect);
      let probs: number[] | null = null;
      if (!moving && !rejected && frame.landmarks !== null && model !== null) {
        const features = normalise(frame.landmarks, aspect);
        if (features !== null) probs = predict(model, features);
      }

      const result = step(decoderRef.current, probs, frame.nowMs, { moving, rejected });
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
        if (result.accepted !== ' ') {
          // A static letter ends any partial J/Z handshape so movement into
          // the next letter cannot be combined into a motion letter.
          jzRef.current.reset();
          speech.speak(result.accepted);
        }
      }
    },
    [publishDisplay, speech.speak, jzRef, motionRef],
  );

  const handleWordFrame = useCallback(
    (frame: HolisticFrame) => {
      const config = wordConfigRef.current;
      if (config === null) return;

      const raw = extractSignFrame(frame.face ?? null, frame.leftHand, frame.rightHand);
      const result = stepWordCapture(wordCaptureRef.current, {
        nowMs: frame.nowMs,
        frame: raw,
        hasHand: frameHasHand(raw),
      });
      wordCaptureRef.current = result.state;
      if (result.completed === null) return;
      if (result.completed.length < WORD_MIN_SIGN_FRAMES) return;

      const features = prepareSignWindow(result.completed);
      if (features === null) return;

      const session = wordSessionRef.current;
      const words = config.words;
      const predictWordFeatures = wordPredictRef.current;

      void predictWordFeatures(features)
        .then((prediction) => {
          if (session !== wordSessionRef.current) return;
          const candidates = rankWordCandidates(
            prediction.probabilities,
            words,
            3,
          );
          const top = candidates[0];
          if (top === undefined) return;
          const confidence = prediction.probabilities[words.indexOf(top.word)] ?? 0;
          if (confidence < WORD_MIN_ADD_CONFIDENCE) {
            setNotice(`Not sure (${wordLabel(top.word)} ${Math.round(confidence * 100)}%), sign again`);
            return;
          }
          publishSentence(appendSentenceWord(sentenceRef.current, candidates));
          const roundedMs = Math.round(prediction.inferenceMs * 10) / 10;
          setModelTimeMs((previous) =>
            previous === roundedMs ? previous : roundedMs,
          );
          setNotice(`Added ${wordLabel(top.word)}`);
        })
        .catch((cause: unknown) => {
          if (session !== wordSessionRef.current) return;
          setNotice(`Word prediction failed: ${detailOf(cause)}`);
        });
    },
    [publishSentence],
  );

  const wordReady = wordModel.status === 'ready' && wordModel.config !== null;

  const handTracker = useHandTracker({
    videoRef,
    canvasRef,
    enabled: camera.isActive && mode === 'letters',
    load: true,
    onFrame: handleLetterFrame,
  });

  const holisticTracker = useHolisticTracker({
    videoRef,
    canvasRef,
    enabled: camera.isActive && mode === 'words' && wordReady,
    load: preloadWords || mode === 'words',
    onFrame: handleWordFrame,
  });

  // Load the word model and pose tracker in the background once the letter
  // model and hand tracker are ready, so they do not slow down first use of
  // Letters and switching to Words does not wait for downloads.
  useEffect(() => {
    if (preloadWords) return;
    if (letterModel.status === 'ready' && handTracker.status === 'ready') {
      setPreloadWords(true);
    }
  }, [preloadWords, letterModel.status, handTracker.status]);

  const activeTracker = mode === 'letters' ? handTracker : holisticTracker;
  const activeModelReady =
    mode === 'letters'
      ? letterModel.status === 'ready' && letterModel.model !== null
      : wordReady;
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
    resetWordCapture();
    setModelTimeMs(null);
    setOpenWordIndex(null);
  }, [camera.isActive, resetPerFrameState, resetWordCapture]);

  useEffect(() => {
    if (activeTracker.status !== 'error') return;
    resetPerFrameState();
    resetWordCapture();
    setModelTimeMs(null);
    setOpenWordIndex(null);
  }, [activeTracker.status, resetPerFrameState, resetWordCapture]);

  useEffect(() => {
    if (mode !== 'words' || wordModel.status === 'ready') return;
    resetWordCapture();
  }, [mode, wordModel.status, resetWordCapture]);

  const handleStart = () => {
    setNotice(null);
    void camera.start();
  };

  const handleStop = () => {
    setNotice(null);
    speech.cancel();
    camera.stop();
    resetPerFrameState();
    resetWordCapture();
    setModelTimeMs(null);
    setOpenWordIndex(null);
  };

  const handleSelectMode = (next: Mode) => {
    if (next === mode) return;
    if (next === 'words') setPreloadWords(true);
    speech.cancel();
    setNotice(null);
    setMode(next);
    resetPerFrameState();
    resetWordCapture();
    setModelTimeMs(null);
    setOpenWordIndex(null);
  };

  const applyTextEdit = (edit: (state: DecoderState) => DecoderState) => {
    resetJZ();
    decoderRef.current = edit(decoderRef.current);
    publishDisplay({
      ...displayRef.current,
      text: decoderRef.current.text,
    });
  };

  const handleUndoWord = () => {
    const previous = sentenceRef.current;
    const next = undoLastWord(previous);
    if (next.length === previous.length) return;
    publishSentence(next);
    setOpenWordIndex((index) =>
      index !== null && index >= next.length ? null : index,
    );
    setNotice('Removed last word');
  };

  const handleClearWordSentence = () => {
    // Ignore any inference that was already in flight when Clear was pressed.
    wordSessionRef.current += 1;
    publishSentence(clearSentence());
    setOpenWordIndex(null);
    setNotice('Cleared sentence');
  };

  const handleSpeakSentence = () => {
    const text = sentenceText(sentenceRef.current);
    if (text === '') return;
    if (!bangla) {
      speech.speakNow(text);
      return;
    }
    const synth = window.speechSynthesis;
    const utterance = new SpeechSynthesisUtterance(
      sentenceRef.current.map((token) => label(token.word)).join(' '),
    );
    utterance.lang = 'bn-BD';
    const voice = synth.getVoices().find((item) => item.lang.startsWith('bn'));
    if (voice) utterance.voice = voice;
    else setNotice('No Bangla voice on this device. Try Chrome or add a Bangla voice.');
    synth.cancel();
    synth.speak(utterance);
  };

  const handleToggleWord = (index: number) => {
    setOpenWordIndex((current) => (current === index ? null : index));
  };

  const handleSelectWordAlternative = (index: number, word: string) => {
    const next = selectSentenceAlternative(sentenceRef.current, index, word);
    publishSentence(next);
    setOpenWordIndex(null);
    setNotice(`Changed to ${wordLabel(word)}`);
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

  const wordConfig = wordModel.config;
  const openWord =
    openWordIndex !== null && sentence[openWordIndex] !== undefined
      ? { index: openWordIndex, token: sentence[openWordIndex] }
      : null;

  return (
    <section className="app" aria-label="Sign to text">
      <div className="mode-switch" role="group" aria-label="Recognition mode">
        <button type="button" aria-pressed={mode === 'letters'} onClick={() => handleSelectMode('letters')}>
          Letters
        </button>
        <button type="button" aria-pressed={mode === 'words'} onClick={() => handleSelectMode('words')}>
          Words
        </button>
      </div>

      {mode === 'words' && (
        <div className="mode-switch" role="group" aria-label="Output language">
          <button type="button" aria-pressed={!bangla} onClick={() => chooseLanguage(false)}>
            English
          </button>
          <button type="button" aria-pressed={bangla} onClick={() => chooseLanguage(true)}>
            বাংলা
          </button>
        </div>
      )}

      <div className="workspace">
        <div className="workspace__camera">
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
            {!camera.isActive && (
              <div className="camera-stage__placeholder">
                <span>Camera preview</span>
                <button type="button" className="button-primary" onClick={handleStart} disabled={!canStart}>
                  Start camera
                </button>
              </div>
            )}
            <p className="camera-status" role="status">
              {statusText}
            </p>
          </div>

          <div className="camera-controls">
            <button type="button" onClick={handleStop} disabled={!canStop}>
              Stop camera
            </button>
            {activeModelError !== null && (
              <button type="button" onClick={mode === 'letters' ? letterModel.retry : wordModel.retry}>
                Retry loading model
              </button>
            )}
            {activeTracker.status === 'error' && (
              <button type="button" onClick={activeTracker.retry}>
                Retry loading tracking
              </button>
            )}
          </div>
          {errors.map((message, index) => (
            <p className="camera-error" role="alert" key={`${index}-${message}`}>
              {message}
            </p>
          ))}
        </div>

        <div className="workspace__output">
          {mode === 'letters' ? (
            <>
              <div className="decoder-output">
                <span className="decoder-letter" aria-label="Current letter">
                  {display.letter ?? '–'}
                </span>
                <span className="decoder-confidence">
                  {display.confidencePercent === null
                    ? handTracker.handPresent ? '…' : 'no hand'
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
                <div className="decoder-bar__fill" style={{ width: `${display.progressPercent}%` }} />
              </div>
              <div className="decoder-text" aria-live="polite" aria-label="Recognised text">
                {display.text}
              </div>
            </>
          ) : (
            <>
          <div
            className="word-sentence"
            aria-live="polite"
            aria-label="Recognised sentence"
          >
            {sentence.length === 0 ? (
              <span className="word-sentence__placeholder">Words appear here.</span>
            ) : (
              sentence.map((token, index) => {
                const uncertain = isLowConfidence(token.confidence);
                const confidencePercent = Math.round(token.confidence * 100);
                if (uncertain) {
                  return (
                    <button
                      key={`${index}-${token.word}`}
                      type="button"
                      className="word-token word-token--uncertain"
                      aria-expanded={openWordIndex === index}
                      title={`${confidencePercent}% confidence. Tap for other guesses.`}
                      onClick={() => handleToggleWord(index)}
                    >
                      {label(token.word)}
                    </button>
                  );
                }
                return (
                  <span
                    key={`${index}-${token.word}`}
                    className="word-token"
                    title={`${confidencePercent}% confidence`}
                  >
                    {label(token.word)}
                  </span>
                );
              })
            )}
          </div>
          {openWord !== null && (
            <div
              className="word-alternatives"
              role="group"
              aria-label={`Other guesses for ${label(openWord.token.word)}`}
            >
              <span>Other guesses:</span>
              {otherCandidates(openWord.token).map((candidate) => (
                <button
                  key={candidate.word}
                  type="button"
                  onClick={() =>
                    handleSelectWordAlternative(openWord.index, candidate.word)
                  }
                >
                  {label(candidate.word)}{' '}
                  <span className="word-confidence">
                    {Math.round(candidate.confidence * 100)}%
                  </span>
                </button>
              ))}
            </div>
          )}
            </>
          )}
      {mode === 'letters' ? (
        <div className="text-controls">
          <button
            type="button"
            onClick={() => applyTextEdit(deleteLastCharacter)}
          >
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
      ) : (
        <div className="text-controls">
          <button
            type="button"
            onClick={handleUndoWord}
            disabled={sentence.length === 0}
          >
            Undo
          </button>
          <button
            type="button"
            onClick={handleClearWordSentence}
            disabled={sentence.length === 0}
          >
            Clear
          </button>
          <button
            type="button"
            onClick={handleSpeakSentence}
            disabled={!speech.supported || sentence.length === 0}
            title={
              speech.supported
                ? 'Read the sentence aloud using this browser’s voice'
                : 'Speech output is not supported in this browser'
            }
          >
            Speak
          </button>
        </div>
      )}
        </div>
      </div>

      <details className="more">
        <summary>Help and details</summary>
        {mode === 'letters' ? (
          <p>Hold a letter steady. For J or Z, draw the letter with your finger.</p>
        ) : (
          <>
            <p>Sign one word, then hold still for a moment. Tap an underlined word to see other guesses.</p>
            {wordConfig !== null && (
              <details className="word-vocabulary">
                <summary>{wordConfig.words.length} supported words</summary>
                <p>{wordConfig.words.map((word) => label(word)).join(', ')}</p>
              </details>
            )}
            <dl className="debug-panel" aria-label="Performance debug">
              <div>
                <dt>Camera FPS</dt>
                <dd>{formatMetric(holisticTracker.metrics.cameraFps)}</dd>
              </div>
              <div>
                <dt>Landmark time</dt>
                <dd>{formatMetric(holisticTracker.metrics.landmarkMs, ' ms')}</dd>
              </div>
              <div>
                <dt>Model time</dt>
                <dd>{formatMetric(modelTimeMs, ' ms')}</dd>
              </div>
            </dl>
          </>
        )}
      </details>
    </section>
  );
}
