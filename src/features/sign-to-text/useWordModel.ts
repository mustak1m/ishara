import { useCallback, useEffect, useRef, useState } from 'react';
import { resolveAssetUrl } from '../../assetUrl';
import {
  parseWordConfig,
  WordModelValidationError,
  type WordConfig,
} from '../../recognition/wordTypes';
import type {
  WordWorkerInitRequest,
  WordWorkerRequest,
  WordWorkerResponse,
} from '../../recognition/wordModel';

/** 250 signs plus extra words by default; open with ?words=250 for the 250 only. */
const USE_ADDON =
  typeof location === 'undefined' || new URLSearchParams(location.search).get('words') !== '250';
export const WORD_CONFIG_PATH = 'models/words/v3/words_config.json';
export const WORD_MODEL_PATH = 'models/words/v3/words_model.onnx';
export const WORD_ORT_MJS_PATH = 'ort/ort-wasm-simd-threaded.mjs';
export const WORD_ORT_WASM_PATH = 'ort/ort-wasm-simd-threaded.wasm';

export type WordModelStatus = 'loading' | 'ready' | 'error';

export type WordPrediction = {
  /** Softmax probabilities in the runtime order from words_config.json. */
  probabilities: number[];
  /** Time spent inside ONNX Runtime session.run() in the worker. */
  inferenceMs: number;
  features?: Float32Array;
};

export type WordModelLoadState = {
  status: WordModelStatus;
  config: WordConfig | null;
  error: string | null;
  retry: () => void;
  predict: (features: Float32Array) => Promise<WordPrediction>;
};

function detailOf(cause: unknown): string {
  if (cause instanceof Error && cause.message.trim() !== '') return cause.message;
  if (typeof cause === 'string' && cause.trim() !== '') return cause;
  return 'unknown error';
}

/** Validate the runtime words_config.json payload with a clear message. */
export function parseWordConfigPayload(raw: unknown): WordConfig {
  try {
    return parseWordConfig(raw);
  } catch (cause) {
    if (cause instanceof WordModelValidationError) {
      throw new Error(`The word config file is invalid: ${cause.message}`);
    }
    throw cause;
  }
}

async function fetchWordConfig(
  url: string,
  signal: AbortSignal,
): Promise<WordConfig> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`Could not load the word config (${url}): ${detailOf(cause)}`);
  }
  if (!response.ok) {
    const statusText = response.statusText ? ` ${response.statusText}` : '';
    throw new Error(
      `Could not load the word config (${url}): HTTP ${response.status}${statusText}`,
    );
  }
  let raw: unknown;
  try {
    raw = await response.json();
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error(`The word config is not valid JSON (${url}): ${detailOf(cause)}`);
  }
  return parseWordConfigPayload(raw);
}

type PendingPrediction = {
  resolve: (prediction: WordPrediction) => void;
  reject: (reason: Error) => void;
};

function createWordWorker(): Worker {
  return new Worker(new URL('./wordModel.worker.ts', import.meta.url), {
    type: 'module',
    name: 'ishara-word-model',
  });
}

/**
 * Load words_config.json at runtime and start the ONNX Runtime Web worker.
 * The word list always comes from the config file, never from source code.
 * When `enabled` is false the worker is not started yet; turning it true later
 * starts loading in the background. Cleanup terminates the worker and rejects
 * pending predictions so React Strict Mode's double mount is safe.
 */
export function useWordModel(enabled = true): WordModelLoadState {
  const configUrl = resolveAssetUrl(WORD_CONFIG_PATH);
  const modelUrl = resolveAssetUrl(WORD_MODEL_PATH);
  const wasmMjsUrl = resolveAssetUrl(WORD_ORT_MJS_PATH);
  const wasmUrl = resolveAssetUrl(WORD_ORT_WASM_PATH);
  const [status, setStatus] = useState<WordModelStatus>('loading');
  const [config, setConfig] = useState<WordConfig | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  const workerRef = useRef<Worker | null>(null);
  const pendingRef = useRef(new Map<number, PendingPrediction>());
  const nextIdRef = useRef(1);

  const predict = useCallback((features: Float32Array): Promise<WordPrediction> => {
    const worker = workerRef.current;
    if (worker === null) {
      return Promise.reject(new Error('Word model is not ready.'));
    }
    const id = nextIdRef.current;
    nextIdRef.current += 1;
    return new Promise<WordPrediction>((resolve, reject) => {
      pendingRef.current.set(id, { resolve, reject });
      const request: WordWorkerRequest = { type: 'infer', id, features };
      worker.postMessage(request);
    });
  }, []);

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let disposed = false;
    let worker: Worker | null = null;
    setStatus('loading');
    setConfig(null);
    setError(null);

    const rejectPending = (message: string) => {
      const pending = [...pendingRef.current.values()];
      pendingRef.current.clear();
      for (const entry of pending) entry.reject(new Error(message));
    };

    const fail = (message: string) => {
      if (disposed) return;
      rejectPending(message);
      if (worker !== null) {
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      }
      setConfig(null);
      setStatus('error');
      setError(message);
    };

    fetchWordConfig(configUrl, controller.signal)
      .then((nextConfig) => {
        if (disposed || controller.signal.aborted) return;
        const addonUrl = USE_ADDON ? resolveAssetUrl('models/words/v3/addon.json') : undefined;
        const created = createWordWorker();
        worker = created;
        workerRef.current = created;

        created.addEventListener('message', (event: MessageEvent<WordWorkerResponse>) => {
          if (disposed) return;
          const message = event.data;
          if (message.type === 'ready') {
            const extraWords = Array.isArray(message.extraWords) ? message.extraWords : [];
            setConfig(
              extraWords.length === 0
                ? nextConfig
                : { ...nextConfig, words: [...nextConfig.words, ...extraWords] },
            );
            setStatus('ready');
            setError(null);
            return;
          }
          if (message.type === 'init-error') {
            fail(`Could not load the word model: ${message.message}`);
            return;
          }
          if (message.type === 'result') {
            const pending = pendingRef.current.get(message.id);
            if (pending === undefined) return;
            pendingRef.current.delete(message.id);
            pending.resolve({
              probabilities: message.probabilities,
              inferenceMs: message.inferenceMs,
              features: message.features,
            });
            return;
          }
          if (message.type === 'error') {
            const pending = pendingRef.current.get(message.id);
            if (pending === undefined) return;
            pendingRef.current.delete(message.id);
            pending.reject(new Error(`Word model inference failed: ${message.message}`));
          }
        });

        created.addEventListener('error', (event: ErrorEvent) => {
          const suffix = event.message ? `: ${event.message}` : '.';
          fail(`Word model worker failed${suffix}`);
        });

        const initRequest: WordWorkerInitRequest = {
          type: 'init',
          version: 'v3',
          addonUrl,
          modelUrl,
          wasmMjsUrl,
          wasmUrl,
          expectedClasses: nextConfig.words.length,
        };
        created.postMessage(initRequest);
      })
      .catch((cause: unknown) => {
        if (disposed || controller.signal.aborted) return;
        setConfig(null);
        setStatus('error');
        setError(detailOf(cause));
      });

    return () => {
      disposed = true;
      controller.abort();
      if (worker !== null) worker.terminate();
      if (workerRef.current === worker) workerRef.current = null;
      rejectPending('Word model was stopped.');
    };
  }, [enabled, configUrl, modelUrl, wasmMjsUrl, wasmUrl, attempt]);

  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  return { status, config, error, retry, predict };
}
