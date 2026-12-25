import { describe, expect, it } from 'vitest';
import {
  DEFAULT_HAND_TRACKER_ASSETS,
  describeHandTrackerError,
  firstHandLandmarks,
  resolveHandTrackerAssets,
} from '../src/camera/useHandTracker';
import { HAND_POINT_COUNT } from '../src/recognition/types';

const rawHand = () =>
  Array.from({ length: HAND_POINT_COUNT }, (_, index) => ({
    x: index / 10,
    y: index / 20,
    z: index / 100,
  }));

describe('MediaPipe hand tracker setup', () => {
  it('self-hosts the wasm and float16/1 model under the Vite base URL', () => {
    expect(DEFAULT_HAND_TRACKER_ASSETS.wasmBasePath).toBe('/mediapipe/wasm');
    expect(DEFAULT_HAND_TRACKER_ASSETS.modelAssetPath).toBe(
      '/mediapipe/hand_landmarker.task',
    );
  });

  it('resolves partial asset overrides for alternative hosting paths', () => {
    expect(resolveHandTrackerAssets()).toEqual(DEFAULT_HAND_TRACKER_ASSETS);
    expect(resolveHandTrackerAssets({ wasmBasePath: '/Ishara/mediapipe/wasm' })).toEqual({
      wasmBasePath: '/Ishara/mediapipe/wasm',
      modelAssetPath: DEFAULT_HAND_TRACKER_ASSETS.modelAssetPath,
    });
    expect(
      resolveHandTrackerAssets({
        wasmBasePath: '/mediapipe/wasm',
        modelAssetPath: '/mediapipe/hand_landmarker.task',
      }),
    ).toEqual({
      wasmBasePath: '/mediapipe/wasm',
      modelAssetPath: '/mediapipe/hand_landmarker.task',
    });
  });
});

describe('firstHandLandmarks', () => {
  it('clones the first complete hand without changing unmirrored coordinates', () => {
    const raw = rawHand();
    const landmarks = firstHandLandmarks({ landmarks: [raw] });

    expect(landmarks).not.toBeNull();
    if (landmarks === null) return;
    expect(landmarks).toHaveLength(HAND_POINT_COUNT);
    expect(landmarks).toEqual(raw);
    expect(landmarks).not.toBe(raw);
    expect(landmarks[0]).not.toBe(raw[0]);
  });

  it('returns null when there is no complete finite hand', () => {
    expect(firstHandLandmarks({})).toBeNull();
    expect(firstHandLandmarks({ landmarks: [] })).toBeNull();
    expect(firstHandLandmarks({ landmarks: [rawHand().slice(0, 20)] })).toBeNull();

    const bad = rawHand();
    bad[4] = { ...bad[4]!, x: Number.NaN };
    expect(firstHandLandmarks({ landmarks: [bad] })).toBeNull();

    const badZ = rawHand();
    badZ[7] = { ...badZ[7]!, z: Number.POSITIVE_INFINITY };
    expect(firstHandLandmarks({ landmarks: [badZ] })).toBeNull();

    const missingZ = rawHand().map(({ x, y }) => ({ x, y }));
    const withDefaultZ = firstHandLandmarks({ landmarks: [missingZ] });
    expect(withDefaultZ?.[0]).toEqual({ x: 0, y: 0, z: 0 });
  });
});

describe('describeHandTrackerError', () => {
  it('explains load failures with a Retry hint and the detail when present', () => {
    const error = describeHandTrackerError(new Error('Failed to fetch'), 'load');
    expect(error.code).toBe('load-failed');
    expect(error.message).toContain('Could not load hand tracking');
    expect(error.message).toContain('Retry');
    expect(error.message).toContain('Failed to fetch');

    const plain = describeHandTrackerError(null, 'load');
    expect(plain.message).not.toContain('()');
  });

  it('explains detection failures and how to restart', () => {
    const error = describeHandTrackerError('bad timestamp', 'detect');
    expect(error.code).toBe('detection-failed');
    expect(error.message).toContain('Hand tracking stopped');
    expect(error.message).toContain('Stop camera');
    expect(error.message).toContain('bad timestamp');
  });
});
