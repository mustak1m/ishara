/**
 * v4 word model (Signo): BiLSTM(48) -> Dense(48, relu) -> softmax, run directly
 * in TypeScript. Frames are the 98-value frames from extractWordFrame.
 */
const T = 30;
const D = 100;
const H = 48;
const LEFT_SHOULDER = 43;
const RIGHT_SHOULDER = 44;
/** Signo's order: 7 pose points, left hand, right hand (frame point indexes). */
const ORDER = [...[42, 43, 44, 45, 46, 47, 48], ...Array.from({ length: 42 }, (_, i) => i)];

export function prepareSignoWindow(frames: readonly Float32Array[]): Float32Array | null {
  const rows: number[][] = [];
  for (const f of frames) {
    const [ax, ay, bx, by] = [LEFT_SHOULDER, RIGHT_SHOULDER].flatMap((p) => [f[p * 2]!, f[p * 2 + 1]!]) as [number, number, number, number];
    const scale = Math.hypot(ax - bx, ay - by);
    if (!(scale >= 0.03)) continue; // shoulders must be visible
    const row = ORDER.flatMap((p) => [(f[p * 2]! - (ax + bx) / 2) / scale, (f[p * 2 + 1]! - (ay + by) / 2) / scale]);
    row.push(Number.isNaN(f[0]!) ? 0 : 1, Number.isNaN(f[42]!) ? 0 : 1);
    rows.push(row.map((v) => (Number.isNaN(v) ? 0 : v)));
  }
  if (rows.length < 5) return null;
  const out = new Float32Array(T * D);
  for (let t = 0; t < T; t++) out.set(rows[Math.round((t * (rows.length - 1)) / (T - 1))]!, t * D);
  return out;
}

export function createSignoModel(weights: Float32Array, classes: number) {
  let offset = 0;
  const take = (n: number) => weights.subarray(offset, (offset += n));
  const lstm = () => ({ kernel: take(D * 4 * H), recurrent: take(H * 4 * H), bias: take(4 * H) });
  const forward = lstm();
  const backward = lstm();
  const dense = { kernel: take(2 * H * H), bias: take(H) };
  const output = { kernel: take(H * classes), bias: take(classes) };
  if (offset !== weights.length || output.bias.length !== classes) {
    throw new Error('Word model v4 weights do not match its word list.');
  }

  const matmul = (x: ArrayLike<number>, layer: { kernel: Float32Array; bias: Float32Array }) =>
    Array.from(layer.bias, (bias, j) => {
      let sum = bias;
      for (let i = 0; i < x.length; i++) sum += x[i]! * layer.kernel[i * layer.bias.length + j]!;
      return sum;
    });
  const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));

  function run(input: Float32Array, cell: ReturnType<typeof lstm>, reverse: boolean): number[] {
    let h = new Array<number>(H).fill(0);
    const c = new Array<number>(H).fill(0);
    for (let step = 0; step < T; step++) {
      const t = reverse ? T - 1 - step : step;
      const z = matmul(input.subarray(t * D, (t + 1) * D), cell);
      for (let i = 0; i < H; i++) {
        for (let j = 0; j < 4 * H; j++) z[j]! += h[i]! * cell.recurrent[i * 4 * H + j]!;
      }
      // gate order: input, forget, cell, output
      h = c.map((previous, i) => {
        c[i] = sigmoid(z[H + i]!) * previous + sigmoid(z[i]!) * Math.tanh(z[2 * H + i]!);
        return sigmoid(z[3 * H + i]!) * Math.tanh(c[i]!);
      });
    }
    return h;
  }

  return (input: Float32Array): number[] => {
    const hidden = [...run(input, forward, false), ...run(input, backward, true)];
    const logits = matmul(matmul(hidden, dense).map((v) => Math.max(0, v)), output);
    const top = Math.max(...logits);
    const exp = logits.map((v) => Math.exp(v - top));
    const total = exp.reduce((a, b) => a + b, 0);
    return exp.map((v) => v / total);
  };
}
