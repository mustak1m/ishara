import { HAND_POINT_COUNT, type Landmark } from '../recognition/types';

/**
 * Standard MediaPipe hand connections (same graph as
 * HandLandmarker.HAND_CONNECTIONS), as pairs of landmark indices.
 */
export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [0, 17],
];

export type HandStyle = {
  lineColor: string;
  lineWidth: number;
  pointColor: string;
  pointRadius: number;
};

export const DEFAULT_HAND_STYLE: Readonly<HandStyle> = {
  lineColor: '#33cc66',
  lineWidth: 4,
  pointColor: '#ff5555',
  pointRadius: 4,
};

/** Clear a 2D canvas, ignoring zero-sized canvases. */
export function clearCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
): void {
  if (!(width > 0) || !(height > 0)) return;
  ctx.clearRect(0, 0, width, height);
}

/**
 * Match the overlay canvas backing store to the video frame size.
 * Returns false when the video has no usable dimensions yet.
 */
export function fitCanvasToVideo(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
): boolean {
  if (!(width > 0) || !(height > 0) || !Number.isFinite(width) || !Number.isFinite(height)) {
    return false;
  }
  const targetWidth = Math.round(width);
  const targetHeight = Math.round(height);
  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth;
    canvas.height = targetHeight;
  }
  return true;
}

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: readonly Landmark[] | null,
  width: number,
  height: number,
  style: Partial<HandStyle>,
): void {
  if (!landmarks || landmarks.length !== HAND_POINT_COUNT) return;

  const resolved: HandStyle = { ...DEFAULT_HAND_STYLE, ...style };

  ctx.save();
  ctx.strokeStyle = resolved.lineColor;
  ctx.lineWidth = resolved.lineWidth;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (const [from, to] of HAND_CONNECTIONS) {
    const a = landmarks[from];
    const b = landmarks[to];
    if (!a || !b) continue;
    const ax = a.x * width;
    const ay = a.y * height;
    const bx = b.x * width;
    const by = b.y * height;
    if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(bx) || !Number.isFinite(by)) {
      continue;
    }
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
  }
  ctx.stroke();

  ctx.fillStyle = resolved.pointColor;
  for (const point of landmarks) {
    const x = point.x * width;
    const y = point.y * height;
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    ctx.beginPath();
    ctx.arc(x, y, resolved.pointRadius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Clear the overlay and draw one hand skeleton in unmirrored image coordinates.
 *
 * MediaPipe landmarks are normalised to [0, 1] relative to the video frame.
 * The model receives these unmirrored coordinates. Use drawMirroredPreview for
 * the visible preview so the video frame and skeleton share one transform.
 */
export function drawHand(
  ctx: CanvasRenderingContext2D,
  landmarks: readonly Landmark[] | null,
  width: number,
  height: number,
  style: Partial<HandStyle> = {},
): void {
  if (!(width > 0) || !(height > 0)) return;
  ctx.clearRect(0, 0, width, height);
  drawSkeleton(ctx, landmarks, width, height, style);
}

/**
 * Draw the mirrored camera preview and its skeleton on the same canvas.
 *
 * Rendering the video frame and the landmarks together in one mirrored
 * coordinate space keeps the tracking overlay exactly over the hand regardless
 * of CSS layout, browser video scaling or device-pixel ratio. Callers still
 * pass the raw unmirrored landmarks to the model.
 */
export function drawMirroredPreview(
  ctx: CanvasRenderingContext2D,
  video: CanvasImageSource,
  landmarks: readonly Landmark[] | null,
  width: number,
  height: number,
  style: Partial<HandStyle> = {},
): void {
  if (!(width > 0) || !(height > 0)) return;
  ctx.clearRect(0, 0, width, height);
  ctx.save();
  ctx.translate(width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, width, height);
  drawSkeleton(ctx, landmarks, width, height, style);
  ctx.restore();
}
