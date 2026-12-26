import { describe, expect, it } from 'vitest';
import {
  DEFAULT_HOLISTIC_TRACKER_ASSETS,
  HOLISTIC_TRACKER_MODEL_PATH,
  HOLISTIC_TRACKER_WASM_PATH,
  holisticFrameParts,
  holisticHandPresent,
  resolveHolisticTrackerAssets,
  type HolisticLandmarkerResultLike,
} from '../src/camera/useHolisticTracker';
import { HAND_POINT_COUNT } from '../src/recognition/types';

type RawPoint = { x: number; y: number; z: number };

function makeHand(offset = 0): RawPoint[] {
  return Array.from({ length: HAND_POINT_COUNT }, (_, index) => ({
    x: offset + index / 100,
    y: index / 200,
    z: 0.1,
  }));
}

function makePose(): RawPoint[] {
  return Array.from({ length: 33 }, (_, index) => ({
    x: index / 100,
    y: index / 200,
    z: 0.2,
  }));
}

function result(
  overrides: Partial<HolisticLandmarkerResultLike> = {},
): HolisticLandmarkerResultLike {
  return {
    poseLandmarks: [makePose()],
    leftHandLandmarks: [makeHand()],
    rightHandLandmarks: [makeHand(0.5)],
    ...overrides,
  };
}

describe('Holistic tracker assets', () => {
  it('self-hosts the shared wasm and holistic model under the Vite base URL', () => {
    expect(HOLISTIC_TRACKER_WASM_PATH).toBe('mediapipe/wasm');
    expect(HOLISTIC_TRACKER_MODEL_PATH).toBe('mediapipe/holistic_landmarker.task');
    expect(DEFAULT_HOLISTIC_TRACKER_ASSETS).toEqual({
      wasmBasePath: '/mediapipe/wasm',
      modelAssetPath: '/mediapipe/holistic_landmarker.task',
    });
  });

  it('resolves partial asset overrides', () => {
    expect(resolveHolisticTrackerAssets()).toEqual(
      DEFAULT_HOLISTIC_TRACKER_ASSETS,
    );
    expect(
      resolveHolisticTrackerAssets({ modelAssetPath: '/cdn/holistic.task' }),
    ).toEqual({
      wasmBasePath: DEFAULT_HOLISTIC_TRACKER_ASSETS.wasmBasePath,
      modelAssetPath: '/cdn/holistic.task',
    });
  });
});

describe('holisticFrameParts', () => {
  it('takes the first pose, left hand and right hand without mirroring', () => {
    const raw = result();
    const rawLeft = raw.leftHandLandmarks?.[0];
    const parts = holisticFrameParts(raw);

    expect(parts.pose).toHaveLength(17);
    expect(parts.pose?.[0]).toEqual({ x: 0, y: 0 });
    expect(parts.pose?.[16]).toEqual({ x: 0.16, y: 0.08 });
    expect(parts.leftHand).toHaveLength(HAND_POINT_COUNT);
    expect(parts.rightHand).toHaveLength(HAND_POINT_COUNT);
    expect(parts.leftHand?.[0]).toEqual({ x: 0, y: 0, z: 0.1 });
    expect(parts.rightHand?.[0]).toEqual({ x: 0.5, y: 0, z: 0.1 });
    expect(parts.leftHand?.[0]).not.toBe(rawLeft?.[0]);
  });

  it('keeps only the first detected hand pair', () => {
    const second = makeHand(0.9);
    const parts = holisticFrameParts(
      result({ leftHandLandmarks: [makeHand(0.1), second] }),
    );
    expect(parts.leftHand?.[0]?.x).toBeCloseTo(0.1);
  });

  it('marks invalid pose points as NaN and ignores short or missing pose', () => {
    const badPose = makePose();
    badPose[11] = { x: Number.NaN, y: 0.4, z: 0 };
    badPose[12] = { x: 0.7, y: Number.POSITIVE_INFINITY, z: 0 };
    const parts = holisticFrameParts(
      result({ poseLandmarks: [badPose] }),
    );
    expect(Number.isNaN(parts.pose?.[11]?.x)).toBe(true);
    expect(Number.isNaN(parts.pose?.[11]?.y)).toBe(true);
    expect(Number.isNaN(parts.pose?.[12]?.y)).toBe(true);
    expect(Number.isNaN(parts.pose?.[12]?.x)).toBe(true);

    expect(
      holisticFrameParts(result({ poseLandmarks: [] })).pose,
    ).toBeNull();
    expect(
      holisticFrameParts(result({ poseLandmarks: [makePose().slice(0, 16)] }))
        .pose,
    ).toBeNull();
  });

  it('rejects incomplete or non-finite hands but keeps the other hand', () => {
    const badLeft = makeHand();
    badLeft[3] = { x: 0.2, y: Number.NaN, z: 0 };
    const parts = holisticFrameParts(
      result({ leftHandLandmarks: [badLeft] }),
    );
    expect(parts.leftHand).toBeNull();
    expect(parts.rightHand).toHaveLength(HAND_POINT_COUNT);

    const shortHands = holisticFrameParts(
      result({
        leftHandLandmarks: undefined,
        rightHandLandmarks: [makeHand().slice(0, 20)],
      }),
    );
    expect(shortHands.leftHand).toBeNull();
    expect(shortHands.rightHand).toBeNull();
  });
});

describe('holisticHandPresent', () => {
  it('requires a visible complete hand, not pose alone', () => {
    expect(
      holisticHandPresent(
        holisticFrameParts(
          result({ leftHandLandmarks: undefined, rightHandLandmarks: undefined }),
        ),
      ),
    ).toBe(false);
    expect(
      holisticHandPresent(holisticFrameParts(result({ leftHandLandmarks: [] }))),
    ).toBe(true);
    expect(
      holisticHandPresent(holisticFrameParts(result({ rightHandLandmarks: [] }))),
    ).toBe(true);
    expect(holisticHandPresent({ pose: [], leftHand: null, rightHand: null })).toBe(
      false,
    );
  });
});
