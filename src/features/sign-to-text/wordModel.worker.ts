/* @vite-ignore */
import * as ort from 'onnxruntime-web/wasm';
import {
  WORD_MODEL_INPUT_NAME,
  WORD_MODEL_OUTPUT_NAME,
  softmaxLogits,
  validateWordFeatures,
  type WordWorkerInitRequest,
  type WordWorkerInferRequest,
  type WordWorkerRequest,
  type WordWorkerResponse,
} from '../../recognition/wordModel';
import { mergeAddon, type Addon } from '../../recognition/addon';
import { SIGN_CHANNELS } from '../../recognition/signFeatures';
import { WORD_FEATURE_COUNT, WORD_SEQ } from '../../recognition/wordTypes';

type WorkerScope = {
  onmessage: ((event: MessageEvent<WordWorkerRequest>) => void) | null;
  postMessage: (message: WordWorkerResponse) => void;
};

const workerScope = globalThis as unknown as WorkerScope;

let session: ort.InferenceSession | null = null;
let expectedClasses = 0;
let addon: Addon | null = null;
let version: 'v2' | 'v3' = 'v2';
let queue: Promise<void> = Promise.resolve();

function detailOf(cause: unknown): string {
  if (cause instanceof Error && cause.message.trim() !== '') return cause.message;
  if (typeof cause === 'string' && cause.trim() !== '') return cause;
  return 'unknown error';
}

async function fetchModelBytes(url: string): Promise<Uint8Array> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (cause) {
    throw new Error(`Could not load the word ONNX model (${url}): ${detailOf(cause)}`);
  }
  if (!response.ok) {
    const statusText = response.statusText ? ` ${response.statusText}` : '';
    throw new Error(
      `Could not load the word ONNX model (${url}): HTTP ${response.status}${statusText}`,
    );
  }
  return new Uint8Array(await response.arrayBuffer());
}

async function fetchAddon(url: string): Promise<Addon> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (cause) {
    throw new Error(`Could not load the extra words (${url}): ${detailOf(cause)}`);
  }
  if (!response.ok) {
    throw new Error(`Could not load the extra words: HTTP ${response.status}`);
  }
  return (await response.json()) as Addon;
}

async function handleInit(request: WordWorkerInitRequest): Promise<void> {
  if (!Number.isInteger(request.expectedClasses) || request.expectedClasses <= 0) {
    throw new Error('expectedClasses must be a positive integer');
  }

  // Single-threaded WASM works without cross-origin isolation (COOP/COEP) and
  // keeps the self-hosted runtime to one mjs + one wasm file.
  version = request.version;
  const inputName = version === 'v3' ? 'points' : WORD_MODEL_INPUT_NAME;
  const outputName = version === 'v3' ? 'scores' : WORD_MODEL_OUTPUT_NAME;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = {
    mjs: request.wasmMjsUrl,
    wasm: request.wasmUrl,
  };

  // Start the addon download immediately so it overlaps the larger ONNX model
  // download and session creation inside this worker.
  const addonTask =
    request.addonUrl !== undefined
      ? fetchAddon(request.addonUrl)
      : Promise.resolve<Addon | null>(null);
  // Mark handled if the model load fails before this task is awaited.
  void addonTask.catch(() => undefined);

  const bytes = await fetchModelBytes(request.modelUrl);
  const sessionTask = ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
  });
  const [nextSession, loadedAddon] = await Promise.all([sessionTask, addonTask]);

  const inputNames = Array.from(nextSession.inputNames);
  if (inputNames.length !== 1 || inputNames[0] !== inputName) {
    throw new Error(
      `word ONNX model input must be "${WORD_MODEL_INPUT_NAME}"; received ${JSON.stringify(inputNames)}`,
    );
  }
  const outputNames = Array.from(nextSession.outputNames);
  if (!outputNames.includes(outputName)) {
    throw new Error(
      `word ONNX model output must be "${WORD_MODEL_OUTPUT_NAME}"; received ${JSON.stringify(outputNames)}`,
    );
  }

  addon = loadedAddon;
  session = nextSession;
  expectedClasses = request.expectedClasses;
  workerScope.postMessage({
    type: 'ready',
    extraWords: addon?.keep ?? [],
  });
}

async function handleInfer(request: WordWorkerInferRequest): Promise<void> {
  const active = session;
  if (active === null) {
    throw new Error('word model is not initialised');
  }
  validateWordFeatures(request.features, version);

  const shape =
    version === 'v3'
      ? [1, request.features.length / SIGN_CHANNELS, SIGN_CHANNELS]
      : [1, WORD_SEQ, WORD_FEATURE_COUNT];
  const input = new ort.Tensor('float32', request.features, shape);
  const startedAt = performance.now();
  const outputs = await active.run({ [version === 'v3' ? 'points' : WORD_MODEL_INPUT_NAME]: input });
  const inferenceMs = performance.now() - startedAt;

  const output = outputs[version === 'v3' ? 'scores' : WORD_MODEL_OUTPUT_NAME];
  if (output === undefined) {
    throw new Error(`word model did not return "${WORD_MODEL_OUTPUT_NAME}"`);
  }
  if (
    output.dims.length !== 2 ||
    output.dims[0] !== 1 ||
    output.dims[1] !== expectedClasses
  ) {
    throw new Error(
      `word model logits must have shape [1, ${expectedClasses}]; received [${output.dims.join(', ')}]`,
    );
  }
  if (!(output.data instanceof Float32Array)) {
    throw new Error('word model logits must be float32');
  }

  const v3 = softmaxLogits(output.data, expectedClasses);
  const extraFeatures = outputs['features']?.data;
  const probabilities =
    addon !== null && extraFeatures instanceof Float32Array
      ? mergeAddon(Array.from(v3), extraFeatures, addon)
      : v3;
  workerScope.postMessage({
    type: 'result',
    id: request.id,
    probabilities,
    inferenceMs,
    ...(extraFeatures instanceof Float32Array ? { features: extraFeatures } : {}),
  });
}

workerScope.onmessage = (event) => {
  const request = event.data;
  queue = queue.then(async () => {
    if (request.type === 'init') {
      try {
        await handleInit(request);
      } catch (cause) {
        workerScope.postMessage({
          type: 'init-error',
          message: detailOf(cause),
        });
      }
      return;
    }
    try {
      await handleInfer(request);
    } catch (cause) {
      workerScope.postMessage({
        type: 'error',
        id: request.id,
        message: detailOf(cause),
      });
    }
  });
};
