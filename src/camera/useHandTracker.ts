import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import type { HandLandmarker as HandLandmarkerTask } from '@mediapipe/tasks-vision';
import { resolveAssetUrl } from '../assetUrl';
import { HAND_POINT_COUNT, type Landmark } from '../recognition/types';
import { clearCanvas, drawHand, fitCanvasToVideo } from './drawHand';

export type HandTrackerAssets = {
  wasmBasePath: string;
  modelAssetPath: string;
};

/** Public asset paths relative to the Vite base URL (self-hosted in T7). */
export const HAND_TRACKER_WASM_PATH = 'mediapipe/wasm';
export const HAND_TRACKER_MODEL_PATH = 'mediapipe/hand_landmarker.task';

/**
 * Self-hosted MediaPipe 0.10.14 assets from public/mediapipe/, resolved against
 * import.meta.env.BASE_URL so root and sub-path deployments both work offline
 * from third-party CDNs.
 */
export const DEFAULT_HAND_TRACKER_ASSETS: Readonly<HandTrackerAssets> = {
  wasmBasePath: resolveAssetUrl(HAND_TRACKER_WASM_PATH),
  modelAssetPath: resolveAssetUrl(HAND_TRACKER_MODEL_PATH),
};

export type HandTrackerStatus = 'loading' | 'ready' | 'error';

export type HandTrackerErrorCode = 'load-failed' | 'detection-failed';

export type HandTrackerError = {
  code: HandTrackerErrorCode;
  message: string;
};

export type HandFrame = {
  /** 21 unmirrored landmarks, or null when no hand is in this frame. */
  landmarks: Landmark[] | null;
  nowMs: number;
  videoWidth: number;
  videoHeight: number;
};

export function resolveHandTrackerAssets(
  assets: Partial<HandTrackerAssets> = {},
): HandTrackerAssets {
  return {
    wasmBasePath: assets.wasmBasePath ?? DEFAULT_HAND_TRACKER_ASSETS.wasmBasePath,
    modelAssetPath: assets.modelAssetPath ?? DEFAULT_HAND_TRACKER_ASSETS.modelAssetPath,
  };
}

function errorDetailOf(cause: unknown): string | null {
  if (typeof cause === 'object' && cause !== null && 'message' in cause) {
    const message = (cause as { message?: unknown }).message;
    if (typeof message === 'string' && message.trim() !== '') return message.trim();
  }
  if (typeof cause === 'string' && cause.trim() !== '') return cause.trim();
  return null;
}

export function describeHandTrackerError(
  cause: unknown,
  phase: 'load' | 'detect',
): HandTrackerError {
  const detail = errorDetailOf(cause);
  if (phase === 'load') {
    return {
      code: 'load-failed',
      message: `Could not load hand tracking. Check your connection, then press Retry.${
        detail ? ` (${detail})` : ''
      }`,
    };
  }
  return {
    code: 'detection-failed',
    message: `Hand tracking stopped because of an error. Press Stop camera, then Start camera to try again.${
      detail ? ` (${detail})` : ''
    }`,
  };
}

type LandmarkSource = { x: number; y: number; z?: number };

export type HandLandmarkerResultLike = {
  landmarks?: ReadonlyArray<ReadonlyArray<LandmarkSource>>;
};

/**
 * Take the first detected hand and return a fresh 21-point array, or null
 * when no complete hand with finite coordinates is present.
 */
export function firstHandLandmarks(result: HandLandmarkerResultLike): Landmark[] | null {
  const hand = result.landmarks?.[0];
  if (!hand || hand.length !== HAND_POINT_COUNT) return null;
  const points: Landmark[] = [];
  for (const point of hand) {
    if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return null;
    const z = point.z ?? 0;
    if (!Number.isFinite(z)) return null;
    points.push({ x: point.x, y: point.y, z });
  }
  return points;
}

type LoadCacheEntry = {
  key: string;
  promise: Promise<HandLandmarkerTask>;
};

let loadCache: LoadCacheEntry | null = null;

async function createHandLandmarker(assets: HandTrackerAssets): Promise<HandLandmarkerTask> {
  const vision = await import('@mediapipe/tasks-vision');
  const fileset = await vision.FilesetResolver.forVisionTasks(assets.wasmBasePath);
  const create = (delegate: 'GPU' | 'CPU') =>
    vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: assets.modelAssetPath, delegate },
      runningMode: 'VIDEO',
      numHands: 1,
    });
  // GPU is much faster when available; fall back where it cannot start.
  return create('GPU').catch(() => create('CPU'));
}

/**
 * Load the MediaPipe HandLandmarker once per asset URL and reuse it across
 * mounts. A failed load clears the cache so Retry can try again.
 */
export function loadHandLandmarker(
  assets: Partial<HandTrackerAssets> = {},
): Promise<HandLandmarkerTask> {
  const resolved = resolveHandTrackerAssets(assets);
  const key = `${resolved.wasmBasePath}\n${resolved.modelAssetPath}`;
  if (loadCache?.key === key) return loadCache.promise;

  const promise = createHandLandmarker(resolved);
  loadCache = { key, promise };
  void promise.catch(() => {
    if (loadCache?.promise === promise) loadCache = null;
  });
  return promise;
}

export type UseHandTrackerOptions = {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  /** Usually camera.isActive: the detection loop runs only while true. */
  enabled: boolean;
  /**
   * Start loading the MediaPipe task immediately (default true); pass false to
   * defer loading until a caller turns it on.
   */
  load?: boolean;
  assets?: Partial<HandTrackerAssets>;
  /** Called after each processed video frame with the unmirrored landmarks. */
  onFrame?: (frame: HandFrame) => void;
};

export type UseHandTrackerResult = {
  status: HandTrackerStatus;
  error: HandTrackerError | null;
  /** True only while the last processed video frame contained a hand. */
  handPresent: boolean;
  retry: () => void;
};

/**
 * Own the MediaPipe HandLandmarker and its VIDEO-mode detection loop.
 *
 * Loads the landmarker on mount (once; shared cache), runs one
 * requestAnimationFrame loop while `enabled` and ready, draws the skeleton on
 * canvasRef, and cancels the loop and clears the overlay on stop/unmount.
 * Per-frame data stays in refs; React state changes only when the status or
 * hand-present value actually changes.
 */
export function useHandTracker({
  videoRef,
  canvasRef,
  enabled,
  load = true,
  assets,
  onFrame,
}: UseHandTrackerOptions): UseHandTrackerResult {
  const [status, setStatus] = useState<HandTrackerStatus>('loading');
  const [error, setError] = useState<HandTrackerError | null>(null);
  const [handPresent, setHandPresent] = useState(false);

  const statusRef = useRef<HandTrackerStatus>('loading');
  const mountedRef = useRef(false);
  const landmarkerRef = useRef<HandLandmarkerTask | null>(null);
  const loadAttemptRef = useRef(0);
  const handPresentRef = useRef(false);
  const onFrameRef = useRef(onFrame);
  // Kept across loop restarts so MediaPipe always sees increasing timestamps.
  const lastTimestampRef = useRef(0);
  const loadedKeyRef = useRef<string | null>(null);
  const inFlightKeyRef = useRef<string | null>(null);

  const wasmBasePath = assets?.wasmBasePath;
  const modelAssetPath = assets?.modelAssetPath;
  const assetKey = `${wasmBasePath ?? ''}\n${modelAssetPath ?? ''}`;

  useEffect(() => {
    onFrameRef.current = onFrame;
  }, [onFrame]);

  const loadTracker = useCallback(() => {
    const attempt = ++loadAttemptRef.current;
    inFlightKeyRef.current = assetKey;
    statusRef.current = 'loading';
    if (mountedRef.current) {
      setStatus('loading');
      setError(null);
    }

    loadHandLandmarker({ wasmBasePath, modelAssetPath })
      .then((landmarker) => {
        if (!mountedRef.current || attempt !== loadAttemptRef.current) return;
        landmarkerRef.current = landmarker;
        statusRef.current = 'ready';
        loadedKeyRef.current = assetKey;
        inFlightKeyRef.current = null;
        setStatus('ready');
        setError(null);
      })
      .catch((cause: unknown) => {
        if (!mountedRef.current || attempt !== loadAttemptRef.current) return;
        landmarkerRef.current = null;
        statusRef.current = 'error';
        loadedKeyRef.current = null;
        inFlightKeyRef.current = null;
        setStatus('error');
        setError(describeHandTrackerError(cause, 'load'));
      });
  }, [wasmBasePath, modelAssetPath, assetKey]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!load) return;
    if (statusRef.current === 'ready' && loadedKeyRef.current === assetKey) return;
    if (inFlightKeyRef.current === assetKey) return;
    loadTracker();
  }, [load, assetKey, loadTracker]);

  const retry = useCallback(() => {
    if (statusRef.current === 'loading') return;
    landmarkerRef.current = null;
    loadedKeyRef.current = null;
    loadTracker();
  }, [loadTracker]);

  useEffect(() => {
    if (!enabled || status !== 'ready') return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      statusRef.current = 'error';
      setStatus('error');
      setError({
        code: 'detection-failed',
        message: 'Hand tracking needs a 2D canvas, which this browser did not provide.',
      });
      return;
    }

    let cancelled = false;
    let animationId = 0;
    let lastVideoTime = -1;

    const finishWithError = (cause: unknown) => {
      cancelled = true;
      cancelAnimationFrame(animationId);
      clearCanvas(ctx, canvas.width, canvas.height);
      if (handPresentRef.current) {
        handPresentRef.current = false;
        setHandPresent(false);
      }
      statusRef.current = 'error';
      setStatus('error');
      setError(describeHandTrackerError(cause, 'detect'));
    };

    const frame = () => {
      if (cancelled) return;
      animationId = requestAnimationFrame(frame);
      if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) return;
      if (video.currentTime === lastVideoTime) return;
      lastVideoTime = video.currentTime;

      fitCanvasToVideo(canvas, video.videoWidth, video.videoHeight);
      const now = performance.now();
      // MediaPipe requires strictly increasing timestamps.
      const timestamp = Math.max(Math.round(now), lastTimestampRef.current + 1);
      lastTimestampRef.current = timestamp;

      let result;
      try {
        result = landmarker.detectForVideo(video, timestamp);
      } catch (cause) {
        finishWithError(cause);
        return;
      }

      const landmarks = firstHandLandmarks(result);
      if (landmarks) {
        drawHand(ctx, landmarks, canvas.width, canvas.height);
      } else {
        clearCanvas(ctx, canvas.width, canvas.height);
      }

      const present = landmarks !== null;
      if (present !== handPresentRef.current) {
        handPresentRef.current = present;
        setHandPresent(present);
      }

      onFrameRef.current?.({
        landmarks,
        nowMs: now,
        videoWidth: video.videoWidth,
        videoHeight: video.videoHeight,
      });
    };

    animationId = requestAnimationFrame(frame);

    return () => {
      cancelled = true;
      cancelAnimationFrame(animationId);
      clearCanvas(ctx, canvas.width, canvas.height);
    };
    // onFrame and assets are read through refs/state; the loop restarts only
    // when tracking becomes enabled or readiness changes.
  }, [enabled, status, videoRef, canvasRef]);

  useEffect(() => {
    if (enabled) return;
    if (!handPresentRef.current) return;
    handPresentRef.current = false;
    setHandPresent(false);
  }, [enabled]);

  return { status, error, handPresent, retry };
}
