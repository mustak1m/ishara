import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import type { HolisticLandmarker as HolisticLandmarkerTask } from '@mediapipe/tasks-vision';
import { resolveAssetUrl } from '../assetUrl';
import { HAND_POINT_COUNT, type Landmark } from '../recognition/types';
import type { WordPoint } from '../recognition/wordFeatures';
import { clearCanvas, drawHands, fitCanvasToVideo } from './drawHand';
import {
  describeHandTrackerError,
  firstHandLandmarks,
  type HandTrackerAssets,
  type HandTrackerError,
  type HandTrackerStatus,
} from './useHandTracker';

/** Public asset paths relative to the Vite base URL (self-hosted). */
export const HOLISTIC_TRACKER_WASM_PATH = 'mediapipe/wasm';
export const HOLISTIC_TRACKER_MODEL_PATH = 'mediapipe/holistic_landmarker.task';

export const DEFAULT_HOLISTIC_TRACKER_ASSETS: Readonly<HandTrackerAssets> = {
  wasmBasePath: resolveAssetUrl(HOLISTIC_TRACKER_WASM_PATH),
  modelAssetPath: resolveAssetUrl(HOLISTIC_TRACKER_MODEL_PATH),
};

export function resolveHolisticTrackerAssets(
  assets: Partial<HandTrackerAssets> = {},
): HandTrackerAssets {
  return {
    wasmBasePath: assets.wasmBasePath ?? DEFAULT_HOLISTIC_TRACKER_ASSETS.wasmBasePath,
    modelAssetPath: assets.modelAssetPath ?? DEFAULT_HOLISTIC_TRACKER_ASSETS.modelAssetPath,
  };
}

export type HolisticFrame = {
  /** Face mesh points, used by the v3 word model. */
  face?: readonly WordPoint[];
  /** First 17 pose landmarks (indices 0..16) or null when pose is missing. */
  pose: WordPoint[] | null;
  leftHand: Landmark[] | null;
  rightHand: Landmark[] | null;
  nowMs: number;
  videoWidth: number;
  videoHeight: number;
};

type LandmarkSource = { x: number; y: number; z?: number };

export type HolisticLandmarkerResultLike = {
  faceLandmarks?: ReadonlyArray<ReadonlyArray<LandmarkSource>>;
  poseLandmarks?: ReadonlyArray<ReadonlyArray<LandmarkSource>>;
  leftHandLandmarks?: ReadonlyArray<ReadonlyArray<LandmarkSource>>;
  rightHandLandmarks?: ReadonlyArray<ReadonlyArray<LandmarkSource>>;
};

export type HolisticParts = {
  face?: readonly WordPoint[];
  pose: WordPoint[] | null;
  leftHand: Landmark[] | null;
  rightHand: Landmark[] | null;
};

/**
 * Pull pose indices 0..16 and the first left/right hand from a Holistic
 * result. Non-finite pose points become NaN so feature extraction can mask
 * them; missing hands stay null.
 */
export function holisticFrameParts(
  result: HolisticLandmarkerResultLike,
): HolisticParts {
  const rawPose = result.poseLandmarks?.[0];
  let pose: WordPoint[] | null = null;
  if (rawPose && rawPose.length >= 17) {
    pose = [];
    for (let i = 0; i < 17; i++) {
      const point = rawPose[i];
      if (
        point &&
        Number.isFinite(point.x) &&
        Number.isFinite(point.y)
      ) {
        pose.push({ x: point.x, y: point.y });
      } else {
        pose.push({ x: Number.NaN, y: Number.NaN });
      }
    }
  }
  const face = result.faceLandmarks?.[0];
  return {
    // Keep the result array as-is; copying all ~478 face points every frame is
    // unnecessary because extractSignFrame reads only the required indices.
    ...(face?.length ? { face } : {}),
    pose,
    leftHand: firstHandLandmarks({ landmarks: result.leftHandLandmarks }),
    rightHand: firstHandLandmarks({ landmarks: result.rightHandLandmarks }),
  };
}

export function holisticHandPresent(parts: HolisticParts): boolean {
  return (
    (parts.leftHand !== null && parts.leftHand.length === HAND_POINT_COUNT) ||
    (parts.rightHand !== null && parts.rightHand.length === HAND_POINT_COUNT)
  );
}

type LoadCacheEntry = {
  key: string;
  promise: Promise<HolisticLandmarkerTask>;
};

let loadCache: LoadCacheEntry | null = null;

/** Refresh the face every N frames; it moves far less than the hands. */
const FACE_EVERY = 3;

type Tracker = Pick<HolisticLandmarkerTask, 'detectForVideo'>;

/**
 * Hands every frame and face every few frames, skipping the body pose that the
 * word model does not use. Much lighter than Holistic.
 */
async function createLightTracker(assets: HandTrackerAssets): Promise<Tracker> {
  const vision = await import('@mediapipe/tasks-vision');
  const fileset = await vision.FilesetResolver.forVisionTasks(assets.wasmBasePath);
  const dir = assets.modelAssetPath.replace(/[^/]*$/, '');
  const build = async (delegate: 'GPU' | 'CPU') => ({
    hands: await vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: `${dir}hand_landmarker.task`, delegate },
      runningMode: 'VIDEO',
      numHands: 2,
    }),
    face: await vision.FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: `${dir}face_landmarker.task`, delegate },
      runningMode: 'VIDEO',
    }),
  });
  const { hands, face } = await build('GPU').catch(() => build('CPU'));
  let count = 0;
  let faces: HolisticLandmarkerResultLike['faceLandmarks'] = [];
  return {
    detectForVideo(video: HTMLVideoElement, timestamp: number) {
      if (count++ % FACE_EVERY === 0 || !faces?.length) {
        faces = face.detectForVideo(video, timestamp).faceLandmarks;
      }
      const found = hands.detectForVideo(video, timestamp);
      // Labels assume a mirrored image; these frames are not, so swap them.
      const isLeft = found.landmarks.map(
        (_, i) => found.handedness[i]?.[0]?.categoryName === 'Right',
      );
      // Two hands with one label: the signer's left is on the image's right.
      if (isLeft.length === 2 && isLeft[0] === isLeft[1]) {
        const first = found.landmarks[0]![0]!.x > found.landmarks[1]![0]!.x;
        isLeft[0] = first;
        isLeft[1] = !first;
      }
      return {
        faceLandmarks: faces,
        leftHandLandmarks: found.landmarks.filter((_, i) => isLeft[i]),
        rightHandLandmarks: found.landmarks.filter((_, i) => !isLeft[i]),
      };
    },
  } as unknown as Tracker;
}

async function createHolisticLandmarker(
  assets: HandTrackerAssets,
): Promise<HolisticLandmarkerTask> {
  const full =
    typeof location !== 'undefined' &&
    new URLSearchParams(location.search).get('tracker') === 'full';
  if (!full) {
    const light = await createLightTracker(assets).catch(() => null);
    if (light) return light as HolisticLandmarkerTask;
  }
  const vision = await import('@mediapipe/tasks-vision');
  const fileset = await vision.FilesetResolver.forVisionTasks(assets.wasmBasePath);
  const create = (delegate: 'GPU' | 'CPU') =>
    vision.HolisticLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: assets.modelAssetPath, delegate },
      runningMode: 'VIDEO',
      outputFaceBlendshapes: false,
      outputPoseSegmentationMasks: false,
    });
  // GPU is usually much faster; fall back where it cannot start.
  return create('GPU').catch(() => create('CPU'));
}

/** Load the HolisticLandmarker once per asset URL and reuse it across mounts. */
export function loadHolisticLandmarker(
  assets: Partial<HandTrackerAssets> = {},
): Promise<HolisticLandmarkerTask> {
  const resolved = resolveHolisticTrackerAssets(assets);
  const key = `${resolved.wasmBasePath}\n${resolved.modelAssetPath}`;
  if (loadCache?.key === key) return loadCache.promise;

  const promise = createHolisticLandmarker(resolved);
  loadCache = { key, promise };
  void promise.catch(() => {
    if (loadCache?.promise === promise) loadCache = null;
  });
  return promise;
}

function describeHolisticError(
  cause: unknown,
  phase: 'load' | 'detect',
): HandTrackerError {
  const base = describeHandTrackerError(cause, phase);
  return {
    code: base.code,
    message: base.message
      .replace('hand tracking', 'pose and hand tracking')
      .replace('Hand tracking', 'Pose and hand tracking'),
  };
}

export type UseHolisticTrackerOptions = {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  /** Usually camera.isActive && mode === 'words'. */
  enabled: boolean;
  /** Start loading the task immediately (default true); pass false to defer. */
  load?: boolean;
  assets?: Partial<HandTrackerAssets>;
  /** Called after each processed video frame with unmirrored landmarks. */
  onFrame?: (frame: HolisticFrame) => void;
};

export type HolisticTrackerMetrics = {
  /** Processed camera frames per second (updated about twice a second). */
  cameraFps: number | null;
  /** Average MediaPipe Holistic detection time per processed frame. */
  landmarkMs: number | null;
};

const EMPTY_METRICS: HolisticTrackerMetrics = {
  cameraFps: null,
  landmarkMs: null,
};

export type UseHolisticTrackerResult = {
  status: HandTrackerStatus;
  error: HandTrackerError | null;
  handPresent: boolean;
  metrics: HolisticTrackerMetrics;
  retry: () => void;
};

/**
 * Own the MediaPipe HolisticLandmarker and its VIDEO-mode detection loop for
 * the 20-word sign model. Loads lazily when `load` becomes true, draws both
 * hand skeletons, and cancels its animation loop on stop/unmount.
 */
export function useHolisticTracker({
  videoRef,
  canvasRef,
  enabled,
  load = true,
  assets,
  onFrame,
}: UseHolisticTrackerOptions): UseHolisticTrackerResult {
  const [status, setStatus] = useState<HandTrackerStatus>('loading');
  const [error, setError] = useState<HandTrackerError | null>(null);
  const [handPresent, setHandPresent] = useState(false);
  const [metrics, setMetrics] = useState<HolisticTrackerMetrics>(EMPTY_METRICS);

  const statusRef = useRef<HandTrackerStatus>('loading');
  const mountedRef = useRef(false);
  const metricsRef = useRef<HolisticTrackerMetrics>(EMPTY_METRICS);
  const landmarkerRef = useRef<HolisticLandmarkerTask | null>(null);
  const loadAttemptRef = useRef(0);
  const handPresentRef = useRef(false);
  const onFrameRef = useRef(onFrame);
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

    loadHolisticLandmarker({ wasmBasePath, modelAssetPath })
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
        setError(describeHolisticError(cause, 'load'));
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
        message: 'Pose and hand tracking needs a 2D canvas, which this browser did not provide.',
      });
      return;
    }

    let cancelled = false;
    let animationId = 0;
    let lastVideoTime = -1;
    let metricWindowStart = 0;
    let metricFrames = 0;
    let metricLandmarkTotal = 0;

    metricsRef.current = EMPTY_METRICS;
    setMetrics(EMPTY_METRICS);

    const publishMetrics = (next: HolisticTrackerMetrics) => {
      if (
        next.cameraFps === metricsRef.current.cameraFps &&
        next.landmarkMs === metricsRef.current.landmarkMs
      ) {
        return;
      }
      metricsRef.current = next;
      setMetrics(next);
    };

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
      setError(describeHolisticError(cause, 'detect'));
    };

    const frame = () => {
      if (cancelled) return;
      animationId = requestAnimationFrame(frame);
      if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) return;
      if (video.currentTime === lastVideoTime) return;
      lastVideoTime = video.currentTime;

      fitCanvasToVideo(canvas, video.videoWidth, video.videoHeight);
      const now = performance.now();
      const timestamp = Math.max(Math.round(now), lastTimestampRef.current + 1);
      lastTimestampRef.current = timestamp;

      const detectStartedAt = performance.now();
      let result;
      try {
        result = landmarker.detectForVideo(video, timestamp);
      } catch (cause) {
        finishWithError(cause);
        return;
      }
      const detectMs = performance.now() - detectStartedAt;

      metricFrames += 1;
      metricLandmarkTotal += detectMs;
      if (metricWindowStart === 0) metricWindowStart = now;
      const metricElapsed = now - metricWindowStart;
      if (metricElapsed >= 500) {
        const fps = (metricFrames * 1000) / metricElapsed;
        publishMetrics({
          cameraFps: Math.round(fps * 10) / 10,
          landmarkMs:
            Math.round((metricLandmarkTotal / metricFrames) * 10) / 10,
        });
        metricWindowStart = now;
        metricFrames = 0;
        metricLandmarkTotal = 0;
      }

      const parts = holisticFrameParts(result);
      const present = holisticHandPresent(parts);
      drawHands(ctx, [parts.leftHand, parts.rightHand], canvas.width, canvas.height);

      if (present !== handPresentRef.current) {
        handPresentRef.current = present;
        setHandPresent(present);
      }

      onFrameRef.current?.({
        face: parts.face,
        pose: parts.pose,
        leftHand: parts.leftHand,
        rightHand: parts.rightHand,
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
  }, [enabled, status, videoRef, canvasRef]);

  useEffect(() => {
    if (enabled) return;
    if (!handPresentRef.current) return;
    handPresentRef.current = false;
    setHandPresent(false);
  }, [enabled]);

  return { status, error, handPresent, metrics, retry };
}
