import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  WORD_FRAME_LENGTH,
  extractWordFrame,
  frameHasHand,
  prepareWordWindow,
} from '../src/recognition/wordFeatures';
import {
  POSE_POINTS,
  WORD_FEATURE_COUNT,
  WORD_SEQ,
} from '../src/recognition/wordTypes';

const ROOT = fileURLToPath(new URL('..', import.meta.url));

type FixtureCase = {
  name: string;
  aspect: number;
  frames: Array<Array<[number | null, number | null]>>;
  features: number[];
};

const fixtures = JSON.parse(
  readFileSync(resolve(ROOT, 'tests/word-fixtures.json'), 'utf8'),
) as { cases: FixtureCase[] };

function frameFromJson(
  json: Array<Array<[number | null, number | null]>>,
): Float32Array[] {
  return json.map((frame) => {
    const values = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    for (let point = 0; point < frame.length; point++) {
      const pair = frame[point];
      if (!pair) continue;
      if (pair[0] !== null) values[point * 2] = pair[0];
      if (pair[1] !== null) values[point * 2 + 1] = pair[1];
    }
    return values;
  });
}

describe('extractWordFrame', () => {
  it('maps left hand, right hand and pose points to the 49-point layout', () => {
    const left = Array.from({ length: 21 }, (_, i) => ({ x: i / 100, y: 0.1 }));
    const right = Array.from({ length: 21 }, (_, i) => ({ x: 0.5, y: i / 100 }));
    const pose = Array.from({ length: 17 }, (_, i) => ({ x: i / 10, y: 0.2 }));
    const frame = extractWordFrame({ leftHand: left, rightHand: right, pose });

    expect(frame).toHaveLength(98);
    expect(frame[0]).toBe(0);
    expect(frame[40]).toBeCloseTo(0.2);
    expect(frame[42]).toBeCloseTo(0.5);
    expect(frame[43]).toBe(0);
    expect(frame[84]).toBe(0);
    expect(frame[85]).toBeCloseTo(0.2);
    for (let i = 0; i < POSE_POINTS.length; i++) {
      expect(frame[(42 + i) * 2]).toBeCloseTo(
        (POSE_POINTS[i] ?? 0) / 10,
      );
      expect(frame[(42 + i) * 2 + 1]).toBeCloseTo(0.2);
    }
  });

  it('marks missing or invalid points as NaN and ignores short arrays', () => {
    const pose = Array.from({ length: 17 }, () => ({
      x: 0.2,
      y: 0.3,
    }));
    pose[11] = { x: Number.NaN, y: 0.3 };
    const frame = extractWordFrame({
      leftHand: [{ x: 0.1, y: 0.1 }],
      rightHand: null,
      pose,
    });
    expect(Number.isNaN(frame[0])).toBe(true);
    expect(frame[42 * 2]).toBeCloseTo(0.2);
    expect(Number.isNaN(frame[43 * 2])).toBe(true);
    expect(frame[44 * 2]).toBeCloseTo(0.2);
    expect(Number.isNaN(frame[0 * 2 + 1])).toBe(true);
    expect(Number.isNaN(frame[21 * 2])).toBe(true);
  });
});

describe('frameHasHand', () => {
  it('only accepts a visible hand, not pose-only frames', () => {
    const frame = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    expect(frameHasHand(frame)).toBe(false);
    frame[42 * 2] = 0.5;
    expect(frameHasHand(frame)).toBe(false);
    frame[20 * 2] = 0.5;
    expect(frameHasHand(frame)).toBe(true);
    frame.fill(Number.NaN);
    frame[41 * 2] = 0.5;
    expect(frameHasHand(frame)).toBe(true);
  });
});

describe('prepareWordWindow', () => {
  it('matches the notebook preprocessing and feature layout at each fixture aspect', () => {
    for (const fixture of fixtures.cases) {
      const frames = frameFromJson(fixture.frames);
      const features = prepareWordWindow(frames, fixture.aspect);
      expect(features, fixture.name).not.toBeNull();
      if (features === null) continue;
      expect(features).toHaveLength(WORD_SEQ * WORD_FEATURE_COUNT);
      let worst = 0;
      for (let i = 0; i < features.length; i++) {
        const expected = fixture.features[i] ?? 0;
        worst = Math.max(worst, Math.abs((features[i] ?? 0) - expected));
        expect(
          Math.abs((features[i] ?? 0) - expected),
          `${fixture.name} feature ${i}`,
        ).toBeLessThan(1e-5);
      }
      expect(worst).toBeLessThan(1e-5);
    }
  });

  it('rejects empty input, too few hand frames and invalid frame lengths', () => {
    const empty = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    expect(prepareWordWindow([], 0.75)).toBeNull();
    expect(prepareWordWindow([empty, empty, empty], 0.75)).toBeNull();

    const frame = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    frame[0] = 0.2;
    frame[1] = 0.3;
    frame[43 * 2] = 0.2;
    frame[43 * 2 + 1] = 0.2;
    frame[44 * 2] = 0.8;
    frame[44 * 2 + 1] = 0.2;
    expect(prepareWordWindow([frame, frame], 0.75)).toBeNull();
    expect(() => prepareWordWindow([new Float32Array(10)], 0.75)).toThrow(
      /word frame must have 98 values/,
    );
  });

  it('rejects non-positive or non-finite aspect ratios', () => {
    expect(() => prepareWordWindow([], 0)).toThrow(/aspect ratio/);
    expect(() => prepareWordWindow([], -1)).toThrow(/aspect ratio/);
    expect(() => prepareWordWindow([], Number.NaN)).toThrow(/aspect ratio/);
    expect(() => prepareWordWindow([], Number.POSITIVE_INFINITY)).toThrow(
      /aspect ratio/,
    );
  });

  it('returns null when shoulders are missing or shoulder width is zero', () => {
    const makeFrame = (leftX: number, rightX: number): Float32Array => {
      const frame = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
      frame[0] = 0.2;
      frame[1] = 0.3;
      frame[43 * 2] = leftX;
      frame[43 * 2 + 1] = 0.2;
      frame[44 * 2] = rightX;
      frame[44 * 2 + 1] = 0.2;
      return frame;
    };
    const noShoulders = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    noShoulders[0] = 0.2;
    noShoulders[1] = 0.3;
    expect(
      prepareWordWindow([noShoulders, noShoulders, noShoulders], 0.75),
    ).toBeNull();
    const zeroWidth = makeFrame(0.5, 0.5);
    expect(prepareWordWindow([zeroWidth, zeroWidth, zeroWidth], 0.75)).toBeNull();
  });

  it('drops no-hand frames before normalising and resampling', () => {
    const frame = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    frame[0] = 0.5;
    frame[1] = 0.4;
    frame[43 * 2] = 0.25;
    frame[43 * 2 + 1] = 0.2;
    frame[44 * 2] = 0.75;
    frame[44 * 2 + 1] = 0.2;
    const noHand = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    noHand[43 * 2] = 0.25;
    noHand[43 * 2 + 1] = 0.2;
    noHand[44 * 2] = 0.75;
    noHand[44 * 2 + 1] = 0.2;
    const features = prepareWordWindow(
      [frame, noHand, frame, noHand, frame],
      0.75,
    );
    expect(features).not.toBeNull();
    if (features === null) return;
    // x is scaled by 0.75 before centring; shoulder width is 0.5 * 0.75 = 0.375.
    // The scaled x cancels against the scaled centre/width; y does not.
    expect(features[0]).toBeCloseTo(0, 5);
    expect(features[1]).toBeCloseTo((0.4 - 0.2) / 0.375, 5);
    expect(features[98]).toBe(1);
    expect(features[99]).toBe(0);
  });

  it('uses the supplied video aspect ratio when scaling x', () => {
    const frame = new Float32Array(WORD_FRAME_LENGTH).fill(Number.NaN);
    frame[0] = 0.5;
    frame[1] = 0.4;
    frame[43 * 2] = 0.25;
    frame[43 * 2 + 1] = 0.2;
    frame[44 * 2] = 0.75;
    frame[44 * 2 + 1] = 0.2;

    const atTrainingAspect = prepareWordWindow([frame, frame, frame], 0.75);
    const atWideAspect = prepareWordWindow([frame, frame, frame], 16 / 9);
    expect(atTrainingAspect).not.toBeNull();
    expect(atWideAspect).not.toBeNull();
    if (atTrainingAspect === null || atWideAspect === null) return;

    // Wider x scales the shoulder width, so the normalised y gets smaller.
    expect(atWideAspect[1]).toBeLessThan(atTrainingAspect[1] ?? 0);
    expect(atWideAspect[1]).toBeCloseTo(
      (0.4 - 0.2) / (0.5 * (16 / 9)),
      5,
    );
  });
});
