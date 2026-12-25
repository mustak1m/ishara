# Ishara

Ishara is an **ASL fingerspelling recogniser and English assistant** for a short
help-desk conversation. It is a technical demonstration in ASL — not a general
translator, and not Bangla Sign Language. Deaf people in Bangladesh mainly use
Bangla Sign Language, so this first version is presented as a demo using public
ASL data.

The working prototype is a single HTML page that recognises 24 static letters
(A–Y without J) from hand landmarks in the browser. This repository is the
React + TypeScript + Vite web app that ports it.

## Status

- **T1 (done):** Vite + React + TypeScript project, folder layout, Vitest,
  `AGENTS.md` and a copy of the system design.
- **T2 (done):** frozen artifacts copied into `ml/`, `legacy/` and
  `public/models/letters/v1/`; `manifest.json` written; 30 parity fixtures
  generated from the joblib with scikit-learn 1.6.1; artifact tests added.
- **T3 (done):** TypeScript recognition core — `types.ts` (model contract and
  strict validation), `normalise.ts` (63-feature preprocessing) and `mlp.ts`
  (forward pass with stable softmax). Parity tests pass against the joblib
  fixtures: class order identical, probabilities within 0.001 (worst observed
  0.0000967 over the 30 fixture cases).
- **T4 (done):** camera and hand tracking hooks (`useCamera`,
  `useHandTracker`), a single-canvas mirrored preview that draws the camera
  frame and hand skeleton together (`drawMirroredPreview` / `drawHand`), and a
  clean start/stop/error UI. Camera tracks and the animation loop stop on
  unmount, and Strict Mode's double mount is handled.
  MediaPipe assets are now self-hosted under `public/mediapipe/` (T7).
- **T5 (done):** pure decoder (`step` in `src/recognition/decoder.ts`:
  8-frame averaging, 0.7 confidence, 0.9 s hold, one-shot add, 1.2 s
  no-hand space) with unit tests, the Letter model loader, and the
  **Sign to text** screen with mirrored preview, skeleton overlay, current
  letter/confidence, hold bar, recognised text and Delete/Space/Clear buttons.
- **T6 (done):** pure personal-sample blending (`0.4 × model + 0.6` on the
  nearest sample within `0.45`, 40 samples per letter, stored only in
  `localStorage`) and the test-mode state machine (24 letters in random order,
  4 s each, majority of the final second). The screen adds **Check accuracy
  (test mode)** with personal samples **off by default**, and **Teach my
  hand** with Record/Forget controls. Scores and mistakes can be saved as JSON.
- **T7 (done; two-phone check deferred by owner):** self-hosted MediaPipe
  0.10.14 wasm, the `float16/1` `hand_landmarker.task` and a manifest with
  SHA-256 hashes under `public/mediapipe/`; defaults resolve from
  `import.meta.env.BASE_URL`; a GitHub Pages workflow builds with the
  repository base path. Verified on a local production preview at `/Ishara/`
  that the model, wasm and task load from the same origin. The owner deferred
  the physical two-phone HTTPS check for now; it has not been performed.
- **Speak aloud (text-to-speech output, done):** an optional **Speak aloud:
  off/on** button uses the browser’s Web Speech API to say each newly accepted
  letter. It starts off, can be toggled at any time, stops speaking when turned
  off or the camera stops, is disabled when the browser has no speech support,
  and adds no dependency. This is sign-to-text output only; speech-to-sign is
  still a later stage.
- **Offline (should-have, done):** production builds emit `sw.js`, a service
  worker that precaches the app shell, model and self-hosted MediaPipe files
  under the Vite base URL after the first online load. Root and sub-path
  offline reloads were verified locally; dev mode does not register it.
- **Later:** J and Z, word signs, speech-to-sign, avatar. These wait for a
  recorded model-only baseline on people outside the training data (not yet
  done). `docs/baseline.md` describes the test-mode protocol, and
  `npm run baseline:summary -- <folder>` summarises the saved JSON reports and
  rejects any run that used taught samples.

No accuracy is claimed for this model: nothing has been measured yet on people
outside the training data, and there is no ASL-fluent reviewer yet. J, Z, word
signs, speech-to-sign and the avatar are not implemented.

## Model artifacts and parity fixtures

- `public/models/letters/v1/model.json` — byte-identical copy of the original
  `ishara_letters.json`, the model the website loads.
- `public/models/letters/v1/manifest.json` — version, classes, architecture,
  feature recipe, training details, artifact hashes and scores. No accuracy
  has been measured, so the scores are `null`.
- `ml/ishara_train_and_export.ipynb`, `ml/ishara_letters.joblib` — unchanged
  copies of the originals. The joblib was written by **scikit-learn 1.6.1**.
- `legacy/ishara.html` — unchanged copy of the original demo. Its embedded
  weights are identical to `model.json`.
- `tests/fixtures.json` — 30 parity cases (10 each at aspect 4:3, 16:9 and
  3:4) generated from the joblib by `ml/make_fixtures.py`. Regenerate with the
  pinned environment in `ml/README.md`; never hand-edit.

`npm run test` checks the model shapes, class order, manifest hashes, the
weights embedded in `legacy/ishara.html` and the fixture format. The T3 parity
tests also compare the TypeScript forward pass with the joblib fixtures at all
three aspects.

## Recognition core (T3)

`src/recognition/` has no React or browser API imports, so it runs in plain
Node tests.

- `types.ts` — `Landmark`, `LetterModel`, `LETTER_CLASSES`, `FEATURE_COUNT`,
  `ModelValidationError` and `parseLetterModel(raw)`. The parser enforces the
  frozen 24-letter order and exact shapes (`63×256`, `256×128`, `128×24`;
  biases `256`, `128`, `24`; all finite) and names the failing path.
- `normalise.ts` — `normalise(points, aspect)` returns a `Float32Array(63)` or
  `null` (wrong point count, non-positive/non-finite aspect, non-finite
  coordinates, zero hand size). Wrist becomes the origin, x/z scale by aspect,
  and landmarks are not mirrored.
- `mlp.ts` — `predict(model, features)` returns 24 probabilities in class
  order: weights + biases, ReLU on the first two layers, max-subtracted
  softmax. It throws on feature/shape mismatches.

Measured parity on the 30 seeded fixture cases: features within one float32
ulp (max `1.2e-7`, test limit `1e-5`), probabilities within `9.7e-5` of the
joblib (test limit `0.001`). These are numerical parity figures, not accuracy
on people.

## Camera and hand tracking (T4)

- `src/camera/useCamera.ts` — `useCamera(videoRef)` owns the
  `getUserMedia` stream (`640×480` ideal, front camera, no audio). `start()`
  attaches and plays the stream; `stop()` stops every track, clears
  `srcObject` and resets the error; unmount does the same and cancels pending
  requests. Failures are mapped to plain messages by `describeCameraError`
  (permission denied, no camera, busy, overconstrained, insecure context,
  unsupported, playback).
- `src/camera/useHandTracker.ts` — `useHandTracker({ videoRef, canvasRef,
  enabled, onFrame, assets })` loads `HandLandmarker` in VIDEO mode with one
  hand, runs a `requestAnimationFrame` loop only while `enabled` and ready,
  and cancels the loop and clears the overlay on stop/unmount. Per-frame
  landmarks stay in refs; React state changes only when tracking status or
  hand presence changes. `onFrame` receives the 21 unmirrored landmarks (or
  `null`) with timestamps and video size for T5's decoder.
- `src/camera/drawHand.ts` — pure 2D-canvas drawing: `drawHand` strokes the 21
  MediaPipe connections and landmark dots in image coordinates, and
  `drawMirroredPreview` draws the video frame and skeleton together on one
  canvas under a shared horizontal mirror. The model still receives unmirrored
  landmarks. A single canvas avoids overlaying a CSS-transformed video, so the
  skeleton stays on the hand across browsers, aspect ratios and scaling.
- `tests/camera.test.ts`, `tests/drawHand.test.ts`, `tests/handTracker.test.ts`
  cover camera constraint/error mapping, drawing geometry, asset overrides and
  landmark extraction.

The app's **Camera and hand tracking** card from T4 starts and stops the
camera, shows the skeleton overlay, and reports load/camera errors in an alert
with a Retry option; T5 turns it into the **Sign to text** screen. The
MediaPipe wasm and `float16/1` hand_landmarker files are self-hosted under
`public/mediapipe/`, resolved against the Vite base URL (see T7 below). No
video leaves the device.

## Decoder and sign-to-text screen (T5)

- `src/recognition/decoder.ts` — pure state machine mirroring `ishara.html`:
  - `step(state, probs, nowMs)` keeps the last 8 probability vectors, averages
    them, and picks the highest class (ties keep the earlier frozen class).
  - When the averaged confidence is **≥ 0.7**, the same letter must be held for
    **0.9 s** before it is appended once. Dropping below the threshold or
    switching letters restarts the hold, and repeating a letter requires a
    change of hand shape.
  - With `probs === null`, a **space** is appended once after more than
    **1.2 s** without a hand, unless the text is empty or already ends in a
    space. History and hold state clear whenever the hand disappears.
  - `createDecoderState`, `resetDecoder`, `deleteLastCharacter`, `appendSpace`
    and `clearText`; all return new state without mutating inputs.
  - `tests/decoder.test.ts` covers 8-frame averaging and tie order, the hold
    timing and one-shot rule, repeat/reshaping, no-hand spacing, purity and
    the text-edit buttons.
- `src/features/sign-to-text/useLetterModel.ts` — fetches
  `models/letters/v1/model.json` via `resolveAssetUrl` (built from
  `import.meta.env.BASE_URL`, so sub-path deploys work), validates it with
  `parseLetterModel`, aborts stale requests (Strict Mode safe) and exposes
  `retry()`. Invalid or missing files produce a plain error message.
- `src/features/sign-to-text/SignToText.tsx` — wires camera frames to
  `normalise` → `predict` → `step`. Per-frame state lives in refs; React
  re-renders only when the displayed letter, confidence, bar progress or text
  changes. The screen shows the mirrored preview with skeleton overlay, current
  letter and confidence, a hold progress bar, recognised text, and
  **Delete / Space / Clear** buttons. Stopping the camera clears per-frame
  decoder state but keeps the text; load and camera failures appear in alerts
  with Retry buttons for the model and tracker.
- `tests/app.test.tsx` and `tests/letterModel.test.ts` cover the screen markup,
  asset URL building and model validation error messages.

The decoder has only been verified with synthetic probability vectors and the
project's parity fixtures, not with a live ASL signer; no accuracy has been
measured.

## Test mode and Teach my hand (T6)

- `src/recognition/personal.ts` — pure personal-sample maths:
  - A sample is a 63-number normalised feature vector labelled with one of the
    24 letters. `PERSONAL_SAMPLE_COUNT` is 40.
  - `nearestPersonalSample` finds the closest sample by Euclidean distance
    (distance ties keep the earlier sample); malformed samples are skipped.
  - `blendPersonalSamples` returns a fresh probability vector. If the nearest
    sample is **strictly closer than 0.45**, every model probability is
    multiplied by **0.4** and **0.6** is added to the matched letter; otherwise
    the model probabilities are unchanged.
  - `parsePersonalSamples` filters untrusted storage data, and
    `replaceLetterSamples` / `taughtLetters` manage the per-letter collection.
- `src/recognition/testMode.ts` — pure test-run state:
  - `createTestSession` shuffles the 24 letters (Fisher–Yates with an injectable
    random source) and starts a **4 s** window for each letter.
  - `advanceTest` collects votes only while less than **1 s** remains in the
    window (including the deadline frame), takes the majority on the deadline
    (ties keep the first-seen candidate; no votes gives `–`), records
    `{ expected, got }` mistakes, and opens the next window at `now + 4000`.
  - `TestResult` records `total`, `correct`, `mistakes` and
    `personalSamplesUsed`; `formatTestResult` appends “model only” or “with
    your taught samples”.
  - `src/recognition/decoder.ts` exports `pushProbabilityFrame` and
    `averagedLetter` so test and teach modes use the same 8-frame smoothing.
- `src/features/test-mode/personalStorage.ts` and `usePersonalSamples.ts` —
  load/save/clear samples in `localStorage` under `ishara_samples`, validating
  every stored entry, ignoring corrupted data, never logging or uploading
  samples, and reporting storage failures in plain text.
- `src/features/test-mode/TeachMyHandPanel.tsx` — select one of the 24 letters,
  3 s countdown, then record 40 samples (pausing text recognition); Cancel and
  **Forget my samples** are available, and taught letters are listed. Completing
  40 samples replaces that letter's stored set; the frozen model is never
  retrained or modified.
- `src/features/test-mode/TestModePanel.tsx` — **Check accuracy (test mode)**
  with the “Use my taught samples in this test (off by default)” checkbox,
  live `Show X (n/24) – seconds` prompt with the active mode stated, result
  summary, and **Save result (.json)**.
- `src/features/test-mode/testReport.ts` and `download.ts` — build and download
  a JSON report with `savedAt`, `total`, `correct`, `mistakes`,
  `personalSamplesUsed`, a plain note that a single run is not an accuracy
  measurement, and no personal sample data.
- `src/features/sign-to-text/SignToText.tsx` — normal sign-to-text uses taught
  samples automatically; starting a test or recording cancels the other, pauses
  text recognition and resets per-frame state. Stopping the camera cancels an
  active run/recording, keeps the text and any completed test result.
- Tests: `tests/personal.test.ts` (sample validation, nearest sample, blend
  weights, 0.45 boundary, replacement), `tests/testMode.test.ts` (shuffle,
  timing, final-second votes, majority/ties, full 24-letter runs, result text),
  `tests/personalStorage.test.ts` (localStorage round-trip, malformed data,
  failures, no logging), `tests/testReport.test.ts` (report and filename), plus
  decoder helper tests and the app markup checks for the new panels.

The test-mode score is a single run on this device; it is not a recorded
accuracy baseline, and correctness has not been verified by an ASL-fluent
reviewer. Personal samples never leave the browser.

## Self-hosted MediaPipe and deployment (T7)

- `public/mediapipe/` contains the four `@mediapipe/tasks-vision@0.10.14` wasm
  files (`wasm/vision_wasm_internal.{js,wasm}` and
  `wasm/vision_wasm_nosimd_internal.{js,wasm}`), the `float16/1`
  `hand_landmarker.task`, and `manifest.json` with the package version, source
  URLs, SHA-256 hashes and sizes. No third-party CDN is requested at runtime.
- `src/assetUrl.ts` joins public paths onto `import.meta.env.BASE_URL`.
  `src/camera/useHandTracker.ts` uses it for `/mediapipe/wasm` and
  `/mediapipe/hand_landmarker.task`; `useLetterModel.ts` uses the same helper
  for the frozen model.
- `.github/workflows/deploy.yml` runs typecheck and tests on pushes to `main`
  and deploys `dist/` with GitHub Pages, building with
  `VITE_BASE=/<repository-name>/` so bundle, model and MediaPipe URLs all
  include the project-site sub-path.
- `tests/mediapipe-artifacts.test.ts` and `tests/handTracker.test.ts` check the
  self-hosted file set, manifest hashes/sizes, base-URL resolution and that the
  default tracker URLs are not remote CDNs.
- `tests/letterModel.test.ts` covers the shared base-URL helper.

To publish on GitHub Pages: push the repository to GitHub, open **Settings →
Pages**, set **Source** to **GitHub Actions**, then push to `main` (or run the
workflow manually). The site is served at
`https://<user>.github.io/<repository>/` over HTTPS. For Cloudflare Pages or a
custom domain, run `npm run build` with `VITE_BASE` set to the site's path (for
example `/` for a root custom domain or `/Ishara/` for a project sub-path).

Local checks completed: production build with `VITE_BASE=/Ishara/` and a
`vite preview` smoke test loaded the model, wasm and task from
`http://127.0.0.1:4176/Ishara/...` with zero external requests and no runtime
errors (only the missing favicon 404). The two-phone HTTPS check has not been
performed; the owner deferred it and it is not required now. Later stages stay
blocked until a real model-only baseline is recorded (see
`docs/baseline.md`).

## Speak aloud (text-to-speech)

- `src/features/sign-to-text/speech.ts` — browser Web Speech adapter
  (`speechSynthesis` + `SpeechSynthesisUtterance`), with injectable synthesis
  helpers for unit tests. Empty text and synthesis errors are handled without
  breaking recognition.
- `src/features/sign-to-text/useSpeechOutput.ts` — keeps the enabled flag in a
  ref for the per-frame callback, starts off, speaks a short “Speech on”
  confirmation when enabled (also unlocking speech on mobile browsers), cancels
  on disable/stop/unmount, and is a no-op when unsupported.
- In `SignToText.tsx`, each automatically accepted letter calls `speech.speak`;
  spaces, manual Delete/Space/Clear and test/teach-mode prompts are silent.
  The **Speak aloud: off/on** button sits with the text controls, uses
  `aria-pressed`, and is disabled with a title explanation when the browser has
  no speech support.
- `tests/speech.test.ts` covers language/rate, cancel-before-speak, empty text
  and failure handling; `tests/app.test.tsx` checks the initial off/disabled
  button markup.
- Browser smoke test: in Chromium the button started `Speak aloud: off`
  (`aria-pressed="false"`, enabled), toggled to `Speak aloud: on` with
  synthesis speaking, and toggling off cancelled it.

## Offline support

- `src/offline/serviceWorker.js` is a template that `vite.config.ts` emits as
  `dist/sw.js` with a content-derived cache version and the list of built
  assets injected at build time.
- On install it precaches the app shell, hashed JS/CSS, the frozen model, and
  the self-hosted MediaPipe wasm and task files, resolving every URL against
  `self.registration.scope` so sub-path deploys work.
- Navigations are network-first with a cached shell fallback; other
  same-origin GET requests are cache-first. Old `ishara-offline-*` caches are
  removed on activate, and the worker takes control of open pages.
- `src/offline/registerServiceWorker.ts` registers `sw.js` only in production
  builds when `navigator.serviceWorker` exists; development and tests are
  safe no-ops, and registration failures never block the app.
- Offline check: after loading the `/Ishara/` preview, waiting for the service
  worker and its 13 cache entries, then stopping `vite preview` and reloading,
  the page, model and MediaPipe files loaded from cache and the screen reached
  “Ready. Press Start camera.” with no alerts.

## Quick start (Windows / PowerShell)

Requires Node.js `^22.12` or `^24` or `>=26`.

```powershell
npm install
npm run dev        # start the dev server
npm run typecheck  # TypeScript strict check
npm run test       # Vitest, single run
npm run build      # typecheck + production build into dist/
npm run preview    # serve the production build locally
```

To build for a sub-path such as a GitHub Pages project site:

```powershell
$env:VITE_BASE = '/Ishara/'
npm run build
```

## Layout

```text
docs/system-design.md             current design (copy of ishara_system_design_v2.md)
AGENTS.md                         rules for agents and contributors
.github/workflows/deploy.yml      GitHub Pages HTTPS deployment (T7)
docs/baseline.md                  model-only baseline protocol (next gate)
scripts/summarize-baseline.mjs    baseline report summary CLI
ml/                               frozen notebook + joblib, make_fixtures.py, README
legacy/                           frozen original ishara.html
public/models/letters/v1/         frozen model.json + manifest.json
public/mediapipe/                 self-hosted wasm, hand_landmarker.task + manifest (T7)
src/assetUrl.ts                   base-URL-aware public asset resolver (T7)
src/offline/                      service worker template + production registration
src/recognition/                  types, normalise, mlp (T3); decoder (T5); personal, testMode (T6)
src/camera/                       useCamera, useHandTracker, drawHand (T4, T7 self-hosted defaults)
src/features/sign-to-text/        SignToText, useLetterModel, speech, useSpeechOutput (T5, T6, TTS)
src/features/test-mode/           TestModePanel, TeachMyHandPanel, storage, report, download (T6)
tests/                            fixtures.json, artifact checks, unit + parity tests
```

## Sources of truth

- `docs/system-design.md` — scope, architecture, requirements, roadmap, tasks.
- `AGENTS.md` — model invariants, coding rules, reporting rules.
- Original files (design, `ishara.html`, `ishara_train_and_export.ipynb`,
  `ishara_letters.json`, `ishara_letters.joblib`) remain unchanged in their
  original location; byte-identical copies live in `docs/`, `legacy/`, `ml/`
  and `public/models/letters/v1/`.

The v1 model is a 63 → 256 → 128 → 24 MLP (52,376 parameters) over MediaPipe
hand landmarks. The model, training notebook and prototype are frozen; a new
model always gets a new version folder.
