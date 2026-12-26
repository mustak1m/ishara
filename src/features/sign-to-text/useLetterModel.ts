import { useCallback, useEffect, useRef, useState } from 'react';
import { resolveAssetUrl } from '../../assetUrl';
import {
  ModelValidationError,
  parseLetterModel,
  type LetterModel,
} from '../../recognition/types';
import {
  recognizeJZFromPath,
  setupJZTemplates,
  type Path as JZPath,
} from '../../recognition/jzMatcher';

export const LETTER_MODEL_PATH = 'models/letters/v1/model.json';
export const JZ_TEMPLATE_PATH = 'models/jz/templates.json';

/** Validate model JSON and wrap shape errors in a clear, user-facing message. */
export function parseLetterModelPayload(raw: unknown): LetterModel {
  try {
    return parseLetterModel(raw);
  } catch (cause) {
    if (cause instanceof ModelValidationError) {
      throw new Error(`The letter model file is invalid: ${cause.message}`);
    }
    throw cause;
  }
}

export type LetterModelStatus = 'loading' | 'ready' | 'error';

export type JZCapturer = {
  /** Append a new fingertip point (in normalized pixel coords). */
  pushPoint: (point: [number, number]) => void;
  /** Advance with a timestamp; returns 'J'/'Z' when capture completes and matches, else null. */
  tick: (nowMs: number, hasHand: boolean) => 'J' | 'Z' | null;
  /** Reset the capture path (e.g. on hand drop or mode switch). */
  reset: () => void;
  /** Current status for debug display. */
  getStatus: () => 'idle' | 'capturing';
};

export type LetterModelLoadState = {
  status: LetterModelStatus;
  model: LetterModel | null;
  error: string | null;
  url: string;
  retry: () => void;
  /** J/Z capture state machine */
  jz: JZCapturer;
};

function detailOf(cause: unknown): string {
  if (cause instanceof Error && cause.message.trim() !== '') return cause.message;
  if (typeof cause === 'string' && cause.trim() !== '') return cause;
  return 'unknown error';
}

async function fetchLetterModel(url: string, signal: AbortSignal): Promise<LetterModel> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`Could not load the letter model (${url}): ${detailOf(cause)}`);
  }
  if (!response.ok) {
    const statusText = response.statusText ? ` ${response.statusText}` : '';
    throw new Error(
      `Could not load the letter model (${url}): HTTP ${response.status}${statusText}`,
    );
  }

  let raw: unknown;
  try {
    raw = await response.json();
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`The letter model file is not valid JSON (${url}): ${detailOf(cause)}`);
  }
  return parseLetterModelPayload(raw);
}

async function fetchJZTemplates(url: string, signal: AbortSignal): Promise<void> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (cause) {
    if (signal.aborted) return;
    return;
  }
  if (!response.ok) return;

  let raw: unknown;
  try {
    raw = await response.json();
  } catch {
    return;
  }
  setupJZTemplates(raw);
}

/** Create a J/Z capture state machine that ends on stillness or hand drop. */
function createJZCapturer(): JZCapturer {
  const STILLNESS_MS = 350;
  const MIN_POINTS = 8;

  const pathRef: { current: JZPath } = { current: [] };
  const lastMsRef: { current: number } = { current: 0 };
  const statusRef: { current: 'idle' | 'capturing' } = { current: 'idle' };

  return {
    pushPoint(point: [number, number]) {
      pathRef.current.push(point);
      if (pathRef.current.length > 256) pathRef.current.shift();
      statusRef.current = 'capturing';
      lastMsRef.current = performance.now();
    },

    tick(nowMs: number, hasHand: boolean): 'J' | 'Z' | null {
      if (!hasHand) {
        const path = pathRef.current;
        const letter = path.length >= MIN_POINTS ? recognizeJZFromPath(path) : null;
        pathRef.current = [];
        statusRef.current = 'idle';
        return letter;
      }

      if (statusRef.current === 'capturing') {
        if (nowMs - lastMsRef.current >= STILLNESS_MS) {
          const path = pathRef.current;
          const letter = path.length >= MIN_POINTS ? recognizeJZFromPath(path) : null;
          pathRef.current = [];
          statusRef.current = 'idle';
          return letter;
        }
      }

      return null;
    },

    reset() {
      pathRef.current = [];
      lastMsRef.current = 0;
      statusRef.current = 'idle';
    },

    getStatus() {
      return statusRef.current;
    },
  };
}

export function useLetterModel(): LetterModelLoadState {
  const url = resolveAssetUrl(LETTER_MODEL_PATH);
  const jzUrl = resolveAssetUrl(JZ_TEMPLATE_PATH);
  const [status, setStatus] = useState<LetterModelStatus>('loading');
  const [model, setModel] = useState<LetterModel | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setStatus('loading');
    setError(null);
    setModel(null);

    fetchLetterModel(url, controller.signal)
      .then((nextModel) => {
        if (controller.signal.aborted) return;
        setModel(nextModel);
        setStatus('ready');
        setError(null);
      })
      .catch((cause: unknown) => {
        if (controller.signal.aborted) return;
        setModel(null);
        setStatus('error');
        setError(detailOf(cause));
      });

    void fetchJZTemplates(jzUrl, controller.signal);

    return () => controller.abort();
  }, [url, jzUrl, attempt]);

  const retry = useCallback(() => setAttempt((value) => value + 1), []);

  const jzRef = useRef<JZCapturer | null>(null);
  if (jzRef.current === null) {
    jzRef.current = createJZCapturer();
  }

  return {
    status,
    model,
    error,
    url,
    retry,
    jz: jzRef.current,
  };
}
