import { describe, expect, it } from 'vitest';
import {
  clearCanvas,
  DEFAULT_HAND_STYLE,
  drawHand,
  drawMirroredPreview,
  fitCanvasToVideo,
  HAND_CONNECTIONS,
} from '../src/camera/drawHand';
import { HAND_POINT_COUNT, type Landmark } from '../src/recognition/types';

type Call = { method: string; args: unknown[] };

function fakeContext(): { ctx: CanvasRenderingContext2D; calls: Call[] } {
  const calls: Call[] = [];
  const record =
    (method: string) =>
    (...args: unknown[]): void => {
      calls.push({ method, args });
    };

  const ctx = {
    clearRect: record('clearRect'),
    save: record('save'),
    restore: record('restore'),
    translate: record('translate'),
    scale: record('scale'),
    drawImage: record('drawImage'),
    beginPath: record('beginPath'),
    moveTo: record('moveTo'),
    lineTo: record('lineTo'),
    stroke: record('stroke'),
    arc: record('arc'),
    fill: record('fill'),
  } as unknown as CanvasRenderingContext2D;

  return { ctx, calls };
}

function makeHand(): Landmark[] {
  return Array.from({ length: HAND_POINT_COUNT }, (_, index) => ({
    x: index / 20,
    y: index / 40,
    z: 0,
  }));
}

const callsOf = (calls: Call[], method: string) => calls.filter((call) => call.method === method);

describe('drawHand', () => {
  it('draws the 21 standard MediaPipe hand connections', () => {
    expect(HAND_CONNECTIONS).toHaveLength(21);
    expect(HAND_CONNECTIONS.every(([a, b]) => a >= 0 && a < 21 && b >= 0 && b < 21)).toBe(true);
    expect(new Set(HAND_CONNECTIONS.map(([a, b]) => `${a}-${b}`)).size).toBe(21);
  });

  it('clears the canvas and draws 21 lines and 21 landmark dots in image coordinates', () => {
    const { ctx, calls } = fakeContext();
    const hand = makeHand();

    drawHand(ctx, hand, 640, 480);

    expect(callsOf(calls, 'clearRect')[0]?.args).toEqual([0, 0, 640, 480]);
    expect(callsOf(calls, 'lineTo')).toHaveLength(21);
    expect(callsOf(calls, 'arc')).toHaveLength(21);
    expect(callsOf(calls, 'stroke')).toHaveLength(1);
    expect(callsOf(calls, 'fill')).toHaveLength(21);
    expect(callsOf(calls, 'save')).toHaveLength(1);
    expect(callsOf(calls, 'restore')).toHaveLength(1);

    // First connection is wrist (0,0) -> thumb base (0.05*640, 0.025*480).
    expect(callsOf(calls, 'moveTo')[0]?.args).toEqual([0, 0]);
    expect(callsOf(calls, 'lineTo')[0]?.args).toEqual([32, 12]);

    // First landmark dot: wrist at (0,0), default radius 4.
    expect(callsOf(calls, 'arc')[0]?.args).toEqual([0, 0, 4, 0, Math.PI * 2]);

    expect(ctx.strokeStyle).toBe(DEFAULT_HAND_STYLE.lineColor);
    expect(ctx.lineWidth).toBe(DEFAULT_HAND_STYLE.lineWidth);
    expect(ctx.lineCap).toBe('round');
    expect(ctx.lineJoin).toBe('round');
    expect(ctx.fillStyle).toBe(DEFAULT_HAND_STYLE.pointColor);
  });

  it('accepts a style override', () => {
    const { ctx, calls } = fakeContext();

    drawHand(ctx, makeHand(), 320, 240, {
      lineColor: '#111111',
      lineWidth: 2,
      pointColor: '#222222',
      pointRadius: 3,
    });

    expect(ctx.strokeStyle).toBe('#111111');
    expect(ctx.lineWidth).toBe(2);
    expect(callsOf(calls, 'arc')[0]?.args[2]).toBe(3);
  });

  it('only clears for null, short or zero-sized data', () => {
    const nullHand = fakeContext();
    drawHand(nullHand.ctx, null, 640, 480);
    expect(nullHand.calls.map((call) => call.method)).toEqual(['clearRect']);

    const shortHand = fakeContext();
    drawHand(shortHand.ctx, makeHand().slice(0, 20), 640, 480);
    expect(shortHand.calls.map((call) => call.method)).toEqual(['clearRect']);

    const zero = fakeContext();
    drawHand(zero.ctx, makeHand(), 0, 480);
    expect(zero.calls).toHaveLength(0);
  });

  it('skips non-finite landmark coordinates instead of drawing them', () => {
    const { ctx, calls } = fakeContext();
    const hand = makeHand();
    hand[0] = { x: Number.NaN, y: 0, z: 0 };

    drawHand(ctx, hand, 640, 480);

    expect(callsOf(calls, 'arc')).toHaveLength(20);
    expect(callsOf(calls, 'lineTo').every((call) => call.args.every(Number.isFinite))).toBe(true);
  });
});

describe('drawMirroredPreview', () => {
  it('draws the video and skeleton together under one mirrored transform', () => {
    const { ctx, calls } = fakeContext();
    const video = { tag: 'fake-video' } as unknown as CanvasImageSource;

    drawMirroredPreview(ctx, video, makeHand(), 640, 480);

    expect(callsOf(calls, 'clearRect')[0]?.args).toEqual([0, 0, 640, 480]);
    expect(callsOf(calls, 'translate')[0]?.args).toEqual([640, 0]);
    expect(callsOf(calls, 'scale')[0]?.args).toEqual([-1, 1]);
    expect(callsOf(calls, 'drawImage')[0]?.args).toEqual([video, 0, 0, 640, 480]);

    const methods = calls.map((call) => call.method);
    const drawImageIndex = methods.indexOf('drawImage');
    expect(drawImageIndex).toBeGreaterThan(methods.indexOf('scale'));
    expect(methods.indexOf('lineTo')).toBeGreaterThan(drawImageIndex);
    expect(methods.lastIndexOf('restore')).toBeGreaterThan(methods.indexOf('fill'));

    // Skeleton is still drawn in raw landmark coordinates; the outer
    // transform mirrors preview and skeleton together.
    expect(callsOf(calls, 'moveTo')[0]?.args).toEqual([0, 0]);
    expect(callsOf(calls, 'lineTo')[0]?.args).toEqual([32, 12]);
  });

  it('draws the camera frame without a skeleton when no hand is detected', () => {
    const { ctx, calls } = fakeContext();
    const video = { tag: 'fake-video' } as unknown as CanvasImageSource;

    drawMirroredPreview(ctx, video, null, 640, 480);

    expect(callsOf(calls, 'drawImage')).toHaveLength(1);
    expect(callsOf(calls, 'lineTo')).toHaveLength(0);
    expect(callsOf(calls, 'arc')).toHaveLength(0);
  });

  it('ignores zero or non-finite dimensions', () => {
    const { ctx, calls } = fakeContext();
    const video = { tag: 'fake-video' } as unknown as CanvasImageSource;

    drawMirroredPreview(ctx, video, makeHand(), 0, 480);
    drawMirroredPreview(ctx, video, makeHand(), 640, Number.NaN);

    expect(calls).toHaveLength(0);
  });
});

describe('fitCanvasToVideo and clearCanvas', () => {
  it('resizes the overlay backing store to the video frame size', () => {
    const canvas = { width: 300, height: 150 } as unknown as HTMLCanvasElement;

    expect(fitCanvasToVideo(canvas, 640, 480)).toBe(true);
    expect(canvas.width).toBe(640);
    expect(canvas.height).toBe(480);

    // Unchanged dimensions do not rewrite the canvas.
    expect(fitCanvasToVideo(canvas, 640, 480)).toBe(true);
    expect(canvas.width).toBe(640);
  });

  it('refuses zero or non-finite video dimensions', () => {
    const canvas = { width: 300, height: 150 } as unknown as HTMLCanvasElement;

    expect(fitCanvasToVideo(canvas, 0, 480)).toBe(false);
    expect(fitCanvasToVideo(canvas, 640, 0)).toBe(false);
    expect(fitCanvasToVideo(canvas, Number.NaN, 480)).toBe(false);
    expect(canvas.width).toBe(300);
    expect(canvas.height).toBe(150);
  });

  it('clearCanvas clears only positive sizes', () => {
    const { ctx, calls } = fakeContext();

    clearCanvas(ctx, 640, 480);
    clearCanvas(ctx, 0, 480);
    clearCanvas(ctx, 640, -1);

    expect(calls).toEqual([{ method: 'clearRect', args: [0, 0, 640, 480] }]);
  });
});
