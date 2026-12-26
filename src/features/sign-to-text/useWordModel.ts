import { useCallback, useEffect, useRef, useState } from 'react';
import { resolveAssetUrl } from '../../assetUrl';
import { createSignoModel } from '../../recognition/signoModel';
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

/** v3 is the default; open the site with ?words=v2 to compare with v2. */
const requested =
  typeof location !== 'undefined' ? new URLSearchParams(location.search).get('words') : null;
export const WORD_MODEL_VERSION: 'v2' | 'v3' | 'v4' =
  requested === 'v2' || requested === 'v4' ? requested : 'v3';
export const WORD_CONFIG_PATH = `models/words/${WORD_MODEL_VERSION}/words_config.json`;
export const WORD_MODEL_PATH = `models/words/${WORD_MODEL_VERSION}/words_model.${WORD_MODEL_VERSION === 'v4' ? 'bin' : 'onnx'}`;
export const WORD_ORT_MJS_PATH = 'ort/ort-wasm-simd-threaded.mjs';
export const WORD_ORT_WASM_PATH = 'ort/ort-wasm-simd-threaded.wasm';

export type WordModelStatus = 'loading' | 'ready' | 'error';

export type WordPrediction = {
  /** Softmax probabilities in the runtime order from words_config.json. */
  probabilities: number[];
  /** Time spent inside ONNX Runtime session.run() in the worker. */
  inferenceMs: number;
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
 * Cleanup terminates the worker and rejects pending predictions so React
 * Strict Mode's double mount is safe.
 */
export function useWordModel(): WordModelLoadState {
  const configUrl = resolveAssetUrl(WORD_CONFIG_PATH);
  const modelUrl = resolveAssetUrl(WORD_MODEL_PATH);
  const wasmMjsUrl = resolveAssetUrl(WORD_ORT_MJS_PATH);
  const wasmUrl = resolveAssetUrl(WORD_ORT_WASM_PATH);
  const [status, setStatus] = useState<WordModelStatus>('loading');
  const [config, setConfig] = useState<WordConfig | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  const workerRef = useRef<Worker | null>(null);
  const signoRef = useRef<((features: Float32Array) => number[]) | null>(null);
  const pendingRef = useRef(new Map<number, PendingPrediction>());
  const nextIdRef = useRef(1);

  const predict = useCallback((features: Float32Array): Promise<WordPrediction> => {
    const signo = signoRef.current;
    if (signo !== null) {
      const start = performance.now();
      const probabilities = signo(features);
      return Promise.resolve({ probabilities, inferenceMs: performance.now() - start });
    }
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
      .then(async (nextConfig) => {
        if (disposed || controller.signal.aborted) return;
        if (WORD_MODEL_VERSION === 'v4') {
          const response = await fetch(modelUrl, { signal: controller.signal });
          if (!response.ok) throw new Error(`Could not load the v4 weights (${response.status}).`);
          const weights = new Float32Array(await response.arrayBuffer());
          signoRef.current = createSignoModel(weights, nextConfig.words.length);
          setConfig(nextConfig);
          setStatus('ready');
          return;
        }
        const created = createWordWorker();
        worker = created;
        workerRef.current = created;

        created.addEventListener('message', (event: MessageEvent<WordWorkerResponse>) => {
          if (disposed) return;
          const message = event.data;
          if (message.type === 'ready') {
            setConfig(nextConfig);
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
          version: WORD_MODEL_VERSION as 'v2' | 'v3',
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
  }, [configUrl, modelUrl, wasmMjsUrl, wasmUrl, attempt]);

  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  return { status, config, error, retry, predict };
}
