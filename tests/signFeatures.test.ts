import { describe, expect, it } from 'vitest';
import { extractSignFrame, prepareSignWindow, SIGN_CHANNELS, SIGN_FRAME_LENGTH } from '../src/recognition/signFeatures';

const face = Array.from({ length: 478 }, (_, i) => ({ x: 0.4 + (i % 20) / 100, y: 0.3 + (i % 17) / 100 }));
const hand = (shift: number) => Array.from({ length: 21 }, (_, i) => ({ x: 0.5 + shift + i / 200, y: 0.6 + i / 300 }));

describe('v3 sign features', () => {
  it('builds 708 finite values per frame, with missing hands as zero', () => {
    const frames = [0, 0.05, 0.15].map((s) => extractSignFrame(face, null, hand(s)));
    expect(frames[0]).toHaveLength(SIGN_FRAME_LENGTH);
    const data = prepareSignWindow(frames)!;
    expect(data).toHaveLength(3 * SIGN_CHANNELS);
    expect(data.every(Number.isFinite)).toBe(true);
    // Left hand follows the 40 lip points; right hand follows the left.
    const right = (40 + 21) * 2;
    expect(data[40 * 2]).toBe(0);
    expect(data[236 + right]).toBeCloseTo(data[SIGN_CHANNELS + right]! - data[right]!, 5);
    expect(data[472 + right]).toBeCloseTo(data[2 * SIGN_CHANNELS + right]! - data[right]!, 5);
    expect(data[2 * SIGN_CHANNELS + 236 + right]).toBe(0);
  });

  it('needs three frames', () => {
    expect(prepareSignWindow([extractSignFrame(face, hand(0), null)])).toBeNull();
  });
});
