import { useCallback, useEffect, useState } from 'react';
import { resolveAssetUrl } from '../../assetUrl';
import {
  ModelValidationError,
  parseLetterModel,
  type LetterModel,
} from '../../recognition/types';

export const LETTER_MODEL_PATH = 'models/letters/v1/model.json';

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

export type LetterModelLoadState = {
  status: LetterModelStatus;
  model: LetterModel | null;
  error: string | null;
  url: string;
  retry: () => void;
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

/**
 * Fetch and validate public/models/letters/v1/model.json once on mount.
 * Aborted requests are ignored, so Strict Mode's mount/cleanup/mount cycle
 * only commits the surviving request; `retry` starts a fresh attempt.
 */
export function useLetterModel(): LetterModelLoadState {
  const url = resolveAssetUrl(LETTER_MODEL_PATH);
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

    return () => controller.abort();
  }, [url, attempt]);

  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  return { status, model, error, url, retry };
}
