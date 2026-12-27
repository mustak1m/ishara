/** Extra words: a linear classifier on the v3 model's 1152 features. */
export type Addon = {
  words: string[];
  keep: string[];
  threshold: number;
  maxV3Confidence: number;
  weights: number[][];
  bias: number[];
};

/** The new word, or null to leave the answer to v3. */
export function guessAddon(features: ArrayLike<number>, v3Max: number, addon: Addon) {
  if (v3Max >= addon.maxV3Confidence) return null;
  let norm = 0;
  for (let i = 0; i < features.length; i++) norm += features[i]! ** 2;
  norm = Math.sqrt(norm) || 1;
  const logits = addon.weights.map((row, k) => {
    let sum = addon.bias[k]!;
    for (let i = 0; i < features.length; i++) sum += (row[i]! * features[i]!) / norm;
    return sum;
  });
  let best = 0;
  logits.forEach((v, k) => {
    if (v > logits[best]!) best = k;
  });
  const p = 1 / logits.reduce((total, v) => total + Math.exp(v - logits[best]!), 0);
  const word = addon.words[best]!;
  return p >= addon.threshold && addon.keep.includes(word) ? { word, p } : null;
}

/** v3 probabilities followed by one slot per kept word; an accepted word ranks first. */
export function mergeAddon(v3: readonly number[], features: ArrayLike<number>, addon: Addon): number[] {
  const v3Max = Math.max(...v3);
  const found = guessAddon(features, v3Max, addon);
  const scale = found ? Math.min(1 - found.p, (found.p * 0.99) / v3Max) : 1;
  return [...v3.map((v) => v * scale), ...addon.keep.map((w) => (w === found?.word ? found.p : 0))];
}
