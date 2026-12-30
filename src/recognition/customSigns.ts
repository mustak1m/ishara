/** Signs taught in the browser, matched by similarity of the model's features. */
export type Example = { word: string; vector: number[] };

const KEY = 'ishara-custom-signs';
/** Raise if normal words turn into taught ones; lower if taught ones are missed. */
export const CUSTOM_MATCH = 0.85;
export const EXAMPLES_NEEDED = 3;
/** At or above this score the model counts as sure of its word. */
export const MODEL_SURE = 0.8;

export function unit(features: ArrayLike<number>): number[] {
  const values = Array.from(features);
  const norm = Math.hypot(...values) || 1;
  return values.map((v) => Math.round((v / norm) * 1e5) / 1e5);
}

export function matchCustom(vector: readonly number[], examples: readonly Example[]) {
  let best: { word: string; score: number } | null = null;
  for (const example of examples) {
    if (examples.filter((e) => e.word === example.word).length < EXAMPLES_NEEDED) continue;
    const score = example.vector.reduce((sum, v, i) => sum + v * (vector[i] ?? 0), 0);
    if (score >= CUSTOM_MATCH && score > (best?.score ?? 0)) best = { word: example.word, score };
  }
  return best;
}

/** Best-scoring clip regardless of threshold, for feedback while teaching. */
export function closest(vector: readonly number[], examples: readonly Example[]) {
  let best: { word: string; score: number } | null = null;
  for (const example of examples) {
    const score = example.vector.reduce((sum, v, i) => sum + v * (vector[i] ?? 0), 0);
    if (!best || score > best.score) best = { word: example.word, score };
  }
  return best;
}

export function loadExamples(): Example[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? '[]') as Example[];
  } catch {
    return [];
  }
}

export function saveExamples(examples: readonly Example[]): boolean {
  try {
    localStorage.setItem(KEY, JSON.stringify(examples));
    return true;
  } catch {
    return false;
  }
}

/** Join clip lists, dropping repeats and anything that is not a clip. */
export function mergeExamples(...lists: unknown[]): Example[] {
  const seen = new Map<string, Example>();
  for (const list of lists) {
    if (!Array.isArray(list)) continue;
    for (const e of list as Example[]) {
      if (typeof e?.word !== 'string' || !Array.isArray(e.vector)) continue;
      seen.set(`${e.word}:${e.vector.slice(0, 16).join()}`, e);
    }
  }
  return [...seen.values()];
}

/** A slightly weaker match counts if the model is unsure and no other taught word is near. */
const NEAR_MATCH = 0.8;
const NEAR_LEAD = 0.08;
const MODEL_UNSURE = 0.5;
/** Added to the cut-off when the model is sure it saw a different word. */
const SURE_EXTRA = 0.05;

/** The one rule used by both Words and Teach, so they cannot disagree. */
export function decide(
  vector: readonly number[],
  examples: readonly Example[],
  modelWord: string,
  modelScore: number,
) {
  const ready = examples.filter(
    (e) => examples.filter((o) => o.word === e.word).length >= EXAMPLES_NEEDED,
  );
  const best = closest(vector, ready);
  if (!best) return { best, need: CUSTOM_MATCH, accepted: false };
  const rival = closest(vector, ready.filter((e) => e.word !== best.word));
  // Each word gets a cut-off that fits how much its own clips vary.
  const clips = ready.filter((e) => e.word === best.word);
  const typical =
    clips.reduce((sum, c) => sum + (closest(c.vector, clips.filter((o) => o !== c))?.score ?? 0), 0) /
    clips.length;
  let need = Math.min(CUSTOM_MATCH, Math.max(NEAR_MATCH - 0.02, typical - 0.04));
  if (modelScore >= MODEL_SURE && modelWord.toLowerCase() !== best.word) need += SURE_EXTRA;
  else if (modelScore < MODEL_UNSURE && rival && best.score - rival.score >= NEAR_LEAD)
    need = Math.min(need, NEAR_MATCH);
  return { best, need, accepted: best.score >= need };
}
