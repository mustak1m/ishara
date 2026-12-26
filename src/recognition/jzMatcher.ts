/**
 * J and Z recogniser for Letters mode.
 *
 * Handshape gate:
 *   - J: only pinky (landmark 20) extended, other fingers folded
 *   - Z: only index (landmark 8) extended, other fingers folded
 *
 * Capture:
 *   - Start when handshape gate triggers
 *   - Record fingertip path while handshape is maintained
 *   - End after ~350 ms of stillness or when hand drops
 *
 * Matching:
 *   - DTW on the live path against J and Z templates
 *   - Also test horizontal flip of the live path, use lower distance
 *   - Reject short paths (< 8 points) and distances above threshold
 *   - Return the best-matching letter ('J' or 'Z') or null if no match
 */

/** A point (x, y) in image pixel space after normalization. */
export type Point = [x: number, y: number];

/** A path is an array of 2D points. */
export type Path = Point[];

/** Match result from the J/Z matcher. */
export type JZMatchResult = {
  /** The recognised letter, or null if no match */
  letter: 'J' | 'Z' | null;
  /** DTW distance for the winning template; Infinity if no match */
  distance: number;
  /** Distance for the runner-up (second-best letter) */
  runnerUpDistance: number;
  /** Whether the handshape gate passed */
  handshapePassed: boolean;
};

// MediaPipe holistic landmark indices
// J tracks landmark 20 (pinky tip), Z tracks landmark 8 (index tip)
const JZ_MIN_PATH_LENGTH = 8;
const JZ_DTW_THRESHOLD = 25; // empirically tuned; lower = stricter

/** Template paths for J and Z, loaded from public/models/jz/templates.json. */
let JZ_TEMPLATES: { J: Path[]; Z: Path[] } | undefined;

/** Initialise J/Z templates from the supplied Kaggle artifact JSON. */
export function setupJZTemplates(templates: unknown): void {
  if (templates === null || typeof templates !== 'object') return;

  const raw = templates as Record<string, unknown>;
  const j = raw['J'];
  const z = raw['Z'];

  // Convert a template list (array of paths) to Path[]; null if malformed.
  const toPaths = (entry: unknown): Path[] | null => {
    if (!Array.isArray(entry)) return null;
    const paths: Path[] = [];
    for (const rawPath of entry) {
      if (!Array.isArray(rawPath)) continue;
      const path: Path = [];
      for (const point of rawPath) {
        if (!Array.isArray(point) || point.length < 2) continue;
        const [x, y] = point;
        if (typeof x !== 'number' || typeof y !== 'number') continue;
        path.push([x, y]);
      }
      if (path.length >= JZ_MIN_PATH_LENGTH) paths.push(path);
    }
    return paths.length > 0 ? paths : null;
  };

  const jPaths = toPaths(j);
  const zPaths = toPaths(z);
  if (jPaths === null || zPaths === null) return;

  JZ_TEMPLATES = { J: jPaths, Z: zPaths };
}

/** Compute Dynamic Time Warping distance between two paths.
 *  Uses squared Euclidean distance between points.
 *  Returns the optimal accumulated distance. */
function dtwDistance(a: Path, b: Path): number {
  const na = a.length;
  const nb = b.length;
  if (na === 0 || nb === 0) return Infinity;

  // DTW matrix dimensions: (na+1) x (nb+1)
  const dtw = new Float64Array((na + 1) * (nb + 1));
  for (let i = 0; i <= na; i++) dtw[i * (nb + 1) + 0] = Infinity;
  for (let j = 0; j <= nb; j++) dtw[0 * (nb + 1) + j] = Infinity;
  dtw[0 * (nb + 1) + 0] = 0;

  for (let i = 1; i <= na; i++) {
    for (let j = 1; j <= nb; j++) {
      const dx = a[i - 1][0] - b[j - 1][0];
      const dy = a[i - 1][1] - b[j - 1][1];
      const cost = dx * dx + dy * dy;
      const above = dtw[(i - 1) * (nb + 1) + j];
      const left = dtw[i * (nb + 1) + j - 1];
      const diag = dtw[(i - 1) * (nb + 1) + j - 1];
      const prev = above < left ? (above < diag ? above : diag) : (left < diag ? left : diag);
      dtw[i * (nb + 1) + j] = cost + prev;
    }
  }

  return dtw[na * (nb + 1) + nb];
}

/** Horizontal flip a path (mirror x coordinates). */
function flipPath(path: Path): Path {
  return path.map(([x, y]): Point => [-x, y]);
}

/** Match a captured path against J and Z templates using DTW with flip invariance. */
export function matchJZ(capturedPath: Path): JZMatchResult {
  if (capturedPath.length < JZ_MIN_PATH_LENGTH || !JZ_TEMPLATES) {
    return {
      letter: null,
      distance: Infinity,
      runnerUpDistance: Infinity,
      handshapePassed: false,
    };
  }

  const templates = JZ_TEMPLATES;
  const flippedCaptured = flipPath(capturedPath);

  const bestDist = (templateList: Path[]): number => {
    let min = Infinity;
    for (const t of templateList) {
      const d1 = dtwDistance(capturedPath, t);
      const d2 = dtwDistance(flippedCaptured, t);
      const d = Math.min(d1, d2);
      if (d < min) min = d;
    }
    return min;
  };

  const distJ = bestDist(templates.J);
  const distZ = bestDist(templates.Z);

  let letter: 'J' | 'Z' | null = null;
  let distance = Infinity;
  let runnerUpDistance = Infinity;

  if (distJ < JZ_DTW_THRESHOLD && distJ <= distZ) {
    letter = 'J';
    distance = distJ;
    runnerUpDistance = distZ;
  } else if (distZ < JZ_DTW_THRESHOLD) {
    letter = 'Z';
    distance = distZ;
    runnerUpDistance = distJ;
  }

  return {
    letter,
    distance,
    runnerUpDistance,
    handshapePassed: true,
  };
}

/** Normalize a raw path: subtract wrist (first point), divide by max dimension. */
export function normalizePath(rawPath: Path): Path {
  if (rawPath.length === 0) return rawPath;

  const wrist = rawPath[0];
  const centered: Path = rawPath.map(
    ([x, y]): Point => [x - wrist[0], y - wrist[1]],
  );

  const xs = centered.map(([x]) => Math.abs(x));
  const ys = centered.map(([y]) => Math.abs(y));
  const maxDim = Math.max(...xs, ...ys);
  if (maxDim === 0) return centered;

  return centered.map(([x, y]): Point => [x / maxDim, y / maxDim]);
}

/** Recognise J or Z from a fully captured path. */
export function recognizeJZFromPath(path: Path): 'J' | 'Z' | null {
  const normalized = normalizePath(path);
  const result = matchJZ(normalized);
  return result.letter;
}
