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
import { WORD_FEATURE_COUNT, WORD_SEQ } from '../../recognition/wordTypes';

type WorkerScope = {
  onmessage: ((event: MessageEvent<WordWorkerRequest>) => void) | null;
  postMessage: (message: WordWorkerResponse) => void;
};

const workerScope = globalThis as unknown as WorkerScope;

let session: ort.InferenceSession | null = null;
let expectedClasses = 0;
let queue: Promise<void> = Promise.resolve();

function detailOf(cause: unknown): string {
  if (cause instanceof Error && cause.message.trim() !== '') return cause.message;
  if (typeof cause === 'string' && cause.trim() !== '') return cause;
  return 'unknown error';
}

async function handleInit(request: WordWorkerInitRequest): Promise<void> {
  if (!Number.isInteger(request.expectedClasses) || request.expectedClasses <= 0) {
    throw new Error('expectedClasses must be a positive integer');
  }

  // Single-threaded WASM works without cross-origin isolation (COOP/COEP) and
  // keeps the self-hosted runtime to one mjs + one wasm file.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = {
    mjs: request.wasmMjsUrl,
    wasm: request.wasmUrl,
  };

  let response: Response;
  try {
    response = await fetch(request.modelUrl);
  } catch (cause) {
    throw new Error(
      `Could not load the word ONNX model (${request.modelUrl}): ${detailOf(cause)}`,
    );
  }
  if (!response.ok) {
    const statusText = response.statusText ? ` ${response.statusText}` : '';
    throw new Error(
      `Could not load the word ONNX model (${request.modelUrl}): HTTP ${response.status}${statusText}`,
    );
  }

  const bytes = new Uint8Array(await response.arrayBuffer());
  const nextSession = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
  });
  const inputNames = Array.from(nextSession.inputNames);
  if (
    inputNames.length !== 1 ||
    inputNames[0] !== WORD_MODEL_INPUT_NAME
  ) {
    throw new Error(
      `word ONNX model input must be "${WORD_MODEL_INPUT_NAME}"; received ${JSON.stringify(inputNames)}`,
    );
  }
  const outputNames = Array.from(nextSession.outputNames);
  if (
    outputNames.length !== 1 ||
    outputNames[0] !== WORD_MODEL_OUTPUT_NAME
  ) {
    throw new Error(
      `word ONNX model output must be "${WORD_MODEL_OUTPUT_NAME}"; received ${JSON.stringify(outputNames)}`,
    );
  }

  session = nextSession;
  expectedClasses = request.expectedClasses;
  workerScope.postMessage({ type: 'ready' });
}

async function handleInfer(request: WordWorkerInferRequest): Promise<void> {
  const active = session;
  if (active === null) {
    throw new Error('word model is not initialised');
  }
  validateWordFeatures(request.features);

  const input = new ort.Tensor('float32', request.features, [
    1,
    WORD_SEQ,
    WORD_FEATURE_COUNT,
  ]);
  const startedAt = performance.now();
  const outputs = await active.run({ [WORD_MODEL_INPUT_NAME]: input });
  const inferenceMs = performance.now() - startedAt;

  const output = outputs[WORD_MODEL_OUTPUT_NAME];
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

  const probabilities = softmaxLogits(output.data, expectedClasses);
  workerScope.postMessage({
    type: 'result',
    id: request.id,
    probabilities,
    inferenceMs,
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
