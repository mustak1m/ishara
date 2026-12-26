import { useCallback, useEffect, useState } from 'react';
import { resolveAssetUrl } from '../../assetUrl';
import {
  loadWordModel,
  parseWordModelManifest,
  type WordModel,
} from '../../recognition/wordModel';
import {
  WordModelValidationError,
  type WordModelManifest,
} from '../../recognition/wordTypes';

export const WORD_MODEL_MANIFEST_PATH = 'models/words/v1/model.json';
export const WORD_MODEL_WEIGHTS_PATH = 'models/words/v1/weights.bin';

function detailOf(cause: unknown): string {
  if (cause instanceof Error && cause.message.trim() !== '') return cause.message;
  if (typeof cause === 'string' && cause.trim() !== '') return cause;
  return 'unknown error';
}

async function fetchJson(url: string, label: string, signal: AbortSignal): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`Could not load the ${label} (${url}): ${detailOf(cause)}`);
  }
  if (!response.ok) {
    const statusText = response.statusText ? ` ${response.statusText}` : '';
    throw new Error(
      `Could not load the ${label} (${url}): HTTP ${response.status}${statusText}`,
    );
  }
  try {
    return await response.json();
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`The ${label} is not valid JSON (${url}): ${detailOf(cause)}`);
  }
}

async function fetchBuffer(
  url: string,
  label: string,
  signal: AbortSignal,
): Promise<ArrayBuffer> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`Could not load the ${label} (${url}): ${detailOf(cause)}`);
  }
  if (!response.ok) {
    const statusText = response.statusText ? ` ${response.statusText}` : '';
    throw new Error(
      `Could not load the ${label} (${url}): HTTP ${response.status}${statusText}`,
    );
  }
  try {
    return await response.arrayBuffer();
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`Could not read the ${label} (${url}): ${detailOf(cause)}`);
  }
}

async function fetchWordModel(
  manifestUrl: string,
  weightsUrl: string,
  signal: AbortSignal,
): Promise<WordModel> {
  const raw = await fetchJson(manifestUrl, 'word model file', signal);
  let manifest: WordModelManifest;
  try {
    manifest = parseWordModelManifest(raw);
  } catch (cause) {
    if (cause instanceof WordModelValidationError) {
      throw new Error(`The word model file is invalid: ${cause.message}`);
    }
    throw cause;
  }
  if (manifest.file !== 'weights.bin') {
    throw new Error(
      `The word model file is invalid: file must be "weights.bin"; received ${JSON.stringify(manifest.file)}`,
    );
  }
  const buffer = await fetchBuffer(weightsUrl, 'word weights file', signal);
  try {
    return loadWordModel(manifest, buffer);
  } catch (cause) {
    if (cause instanceof WordModelValidationError) {
      throw new Error(`The word model file is invalid: ${cause.message}`);
    }
    throw cause;
  }
}

export type WordModelStatus = 'loading' | 'ready' | 'error';

export type WordModelLoadState = {
  status: WordModelStatus;
  model: WordModel | null;
  error: string | null;
  retry: () => void;
};

/**
 * Fetch and validate public/models/words/v1/{model.json,weights.bin} once on
 * mount. Aborts stale requests so Strict Mode's double mount is safe.
 */
export function useWordModel(): WordModelLoadState {
  const manifestUrl = resolveAssetUrl(WORD_MODEL_MANIFEST_PATH);
  const weightsUrl = resolveAssetUrl(WORD_MODEL_WEIGHTS_PATH);
  const [status, setStatus] = useState<WordModelStatus>('loading');
  const [model, setModel] = useState<WordModel | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setStatus('loading');
    setError(null);

    fetchWordModel(manifestUrl, weightsUrl, controller.signal)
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
  }, [manifestUrl, weightsUrl, attempt]);

  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  return { status, model, error, retry };
}
