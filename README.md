# Ishara

Ishara is an **ASL fingerspelling and word-sign recogniser** for a short
help-desk conversation. It is a technical demonstration in ASL, not a general
translator and not Bangla Sign Language. Deaf people in Bangladesh mainly use
Bangla Sign Language, so this is presented as a demo using public ASL data.

The web app runs two frozen models in the browser on the device:

- **24 static letters** (A-Y without J or Z; J and Z are matched from fingertip motion by rules) from one hand, using the original
  scikit-learn MLP ported to TypeScript.
- **250 isolated word signs** (v3, network by Hoyeol Sohn, MIT; see
  `public/models/words/v3/NOTICE.md`),
  using MediaPipe holistic landmarks and ONNX Runtime Web in a Web Worker. The
  word list is read from `words_config.json` at runtime; signs are captured
  hands-free and appended to a sentence.

No video or landmarks leave the device. Speech-to-sign and the avatar
are not implemented.

## Features

- **Letters:** mirrored camera preview with a hand skeleton overlay, 8-frame
  probability averaging, accept a letter at 0.7 confidence held for 0.9 s, and
  an automatic space after 1.2 s without a hand. Delete, Space and Clear edit
  the text.
- **Words:** a **Letters | Words** switch. Words mode uses the self-hosted
  MediaPipe `HolisticLandmarker` (pose plus both hands), extracts 49 landmarks
  per frame, captures a sign hands-free (starts when a hand appears, ends when
  the hand drops or stays still for `WORD_PAUSE_LENGTH_MS`, currently 650 ms),
  preprocesses the captured frames into the notebook's 32 x 198 tensor and runs
  the supplied ONNX model once per sign in a Web Worker. The top word is
  appended automatically. Words below `WORD_CONFIDENCE_THRESHOLD` (currently
  0.6) are underlined; tapping one reveals the other two top guesses and
  choosing one corrects the sentence without blocking the next sign. Undo,
  Clear and Speak buttons operate on the sentence, and a small debug panel
  shows camera FPS, landmark time and model inference time. Display aliases:
  `thankyou` → "thank you", `wake` → "wake / awake", `listen` → "listen / hear",
  `look` → "look / see", `mouth` → "mouth / lips", `pen` → "pen / pencil".
- **Speak aloud:** an optional Web Speech API button, off by default, that
  auto-speaks newly accepted letters. In Words mode the **Speak** button reads
  the whole sentence aloud on demand.
- **Offline:** a production service worker precaches the app shell, both
  models, the self-hosted ONNX Runtime Web files and the self-hosted MediaPipe
  assets.
- **Removed:** the **Check accuracy (test mode)** panel, **Teach my hand**
  panel and all personal-sample storage or blending code. The site no longer
  collects or stores samples in `localStorage`.

The `words_config.json` artifact records held-out scores from its Kaggle split
(4 signers, 16,596 test recordings; recorded top-1 about 67.5% and top-3 about
80.7%). Those are supplied artifact figures, not a live accuracy measurement of
this website, and correctness has not been verified by an ASL-fluent reviewer.
See `AGENTS.md` for reporting rules.

## Model artifacts and parity fixtures

Letter model (unchanged):

- `public/models/letters/v1/model.json` - frozen v1 model, 63 -> 256 (ReLU) ->
  128 (ReLU) -> 24 (softmax), 52,376 parameters, trained with scikit-learn.
- `public/models/letters/v1/manifest.json` - version, classes, feature recipe,
  hashes and `null` scores (no accuracy measured for the site).
- `ml/ishara_train_and_export.ipynb`, `ml/ishara_letters.joblib` - unchanged
  originals. The joblib requires **scikit-learn 1.6.1**.
- `legacy/ishara.html` - unchanged prototype.
- `tests/fixtures.json` - 30 parity cases (10 each at 4:3, 16:9 and 3:4)
  generated from the joblib by `ml/make_fixtures.py`.

Word model (v2, available with ?words=v2; v1 kept frozen but no longer loaded):

- `ml/words250/words_model.onnx`, `words_config.json`, `words_model.pt` and
  `ishara_words250_kaggle.ipynb` - unchanged supplied originals.
- `public/models/words/v2/words_model.onnx` and `words_config.json` - the
  supplied ONNX model (input `features` float32 `[1, 32, 198]`, output `logits`
  float32 `[1, 245]`) and runtime config (245 classes, in order starting `TV`
  and ending `zipper`). The site reads the word list from
  `words_config.json`; it is never hardcoded.
- `public/models/words/v2/model.json` - our manifest with hashes, shapes,
  source provenance and supplied scores marked as not site-measured.
- `public/ort/ort-wasm-simd-threaded.mjs`, `.wasm` and `manifest.json` -
  self-hosted ONNX Runtime Web `1.31.1` wasm runtime files for the worker.
- `ml/words250/make_word_fixtures.py` - generates the v2 parity oracle from the
  supplied ONNX model (does not retrain or alter it).
- `tests/word-fixtures.json` - 4 parity cases at varied video aspects with raw
  frames, expected 32 x 198 features, raw logits and 245-class softmax
  probabilities.
- `ml/words/` and `public/models/words/v1/` - frozen 20-word v1 originals
  (`weights.bin` + `model.json`, PyTorch notebook, export scripts). Untouched
  and not loaded by the current site; `tests/word-artifacts.test.ts` checks
  their hashes.

`npm run test` checks artifact hashes, shapes, manifests and parity: the
TypeScript feature extractor matches the v2 fixtures within 1e-5, ONNX Runtime
Web matches the ONNX probabilities within 0.001 for every word fixture, and the
letter model matches the joblib within 0.001 on every letter fixture.

## Recognition core

`src/recognition/` contains no React or browser API imports, so it runs in
plain Node tests.

- `types.ts`, `normalise.ts`, `mlp.ts` - frozen letter model validation,
  63-feature preprocessing and MLP forward pass.
- `decoder.ts` - letter smoothing, timing, hold-to-accept and text editing.
- `wordTypes.ts`, `wordFeatures.ts`, `wordModel.ts`, `wordResults.ts`,
  `wordCapture.ts`, `wordSentence.ts`, `wordSettings.ts` - runtime word config
  validation and display aliases, raw 49-point frame extraction, notebook
  preprocessing/features, worker protocol/softmax/validation helpers, top-3
  ranking, hands-free capture state machine, sentence tokens/corrections and
  tuning constants.

Word feature recipe (must match the supplied v2 notebook; aspect differs at
inference):

1. Each frame has 49 points x (x, y): left hand 0-20, right hand 21-41, pose
   indices `[0, 11, 12, 13, 14, 15, 16]` as points 42-48; missing points are
   NaN.
2. Drop frames without a visible hand; need at least 3 frames.
3. Multiply x by `videoWidth / videoHeight` at runtime (training assumed
   0.75), centre on the two shoulders, divide by mean shoulder width.
4. Resample to 32 frames with `linspace(...).round()` (ties to even).
5. Emit 198 features per frame: 98 positions, 2 hand-present flags and 98
   movement values.

The worker loads `public/models/words/v2/words_model.onnx` via the
self-hosted runtime in `public/ort/` (`numThreads = 1`), validates input/output
names and logits length, and applies softmax. Capture runs when a hand appears
and completes after a short stillness or when the hand drops; each completed
sign is predicted once. The top guess is appended automatically, and low
confidence words can be corrected from their other top-two guesses.

## Camera and tracking

- `src/camera/useCamera.ts` - owns the `getUserMedia` stream and stops every
  track on stop/unmount.
- `src/camera/useHandTracker.ts` - loads `HandLandmarker` (letters, one hand)
  in VIDEO mode, runs one `requestAnimationFrame` loop while enabled, and
  draws the skeleton overlay.
- `src/camera/useHolisticTracker.ts` - lazily loads `HolisticLandmarker`
  (words, pose plus both hands), draws both hand skeletons, publishes camera
  FPS and landmark processing time, and cleans up its loop on stop/unmount.
- `src/camera/drawHand.ts` - pure canvas skeleton drawing for one or two hands.
- `useLetterModel.ts` / `useWordModel.ts` - fetch and validate assets relative
  to `import.meta.env.BASE_URL`, ignore aborted Strict Mode requests, and
  expose retry controls. The word loader reads `words_config.json` at runtime
  and starts `wordModel.worker.ts`, which runs ONNX Runtime Web and returns
  probabilities plus inference time.
- `SignToText.tsx` - wires the camera, trackers, models, hands-free word
  capture, sentence tokens/alternatives, text controls, debug metrics and
  speech output. Per-frame data stays in refs; React state is updated only when
  displayed values change.

MediaPipe wasm/task files and the ONNX Runtime Web wasm runtime are self-hosted
under `public/mediapipe/` and `public/ort/`: `hand_landmarker.task` for letters
and `holistic_landmarker.task` for words, both from
`@mediapipe/tasks-vision@0.10.14`, plus the ORT `1.31.1` files, with SHA-256
entries in their `manifest.json` files. No CDN is needed at runtime.

## Commands (Windows / PowerShell)

```powershell
npm install        # Node ^22.12 || ^24 || >=26
npm run dev        # Vite dev server
npm run typecheck  # tsc --noEmit
npm run test       # Vitest, single run
npm run build      # typecheck + production build into dist/
npm run preview    # serve the production build
```

For a sub-path deployment, set the Vite base before building, e.g.:

```powershell
$env:VITE_BASE = '/Ishara/'; npm run build
```

Letter fixtures are regenerated only with scikit-learn 1.6.1 (see
`ml/README.md`): `python ml/make_fixtures.py`. Word fixtures use the supplied
v2 ONNX model and Python `onnxruntime`:
`python ml/words250/make_word_fixtures.py`. Neither script retrains anything.

## Layout

```text
ishara/
  AGENTS.md                      rules and invariants for contributors
  README.md
  docs/system-design.md          design and roadmap
  docs/baseline.md               model-only baseline protocol
  scripts/summarize-baseline.mjs baseline report summary
  .github/workflows/deploy.yml   GitHub Pages HTTPS deploy
  ml/                            frozen letter notebook/joblib, make_fixtures.py
  ml/words/                      frozen v1 word notebook/config/model + export scripts
  ml/words250/                   supplied v2 word notebook/config/PyTorch/ONNX + fixture script
  legacy/                        frozen ishara.html prototype
  public/models/letters/v1/      frozen letter model.json + manifest.json
  public/models/words/v1/        frozen v1 word weights.bin + model.json (not loaded)
  public/models/words/v2/        active words_model.onnx + words_config.json + manifest
  public/ort/                    self-hosted ONNX Runtime Web wasm runtime + manifest
  public/mediapipe/              self-hosted wasm + hand/holistic task files + manifest
  src/assetUrl.ts                base-URL-aware public asset resolver
  src/offline/                   service worker template + registration
  src/recognition/               letters, words, decoder (no React/browser APIs)
  src/camera/                    useCamera, useHandTracker, useHolisticTracker, drawHand
  src/features/sign-to-text/     SignToText, model loaders, speech output
  tests/                         artifact, unit, parity and screen tests
```

## Sources of truth

- `docs/system-design.md` - scope, architecture, roadmap and T1-T7 tasks.
- `AGENTS.md` - model invariants, coding rules and reporting rules.
- Frozen originals remain unchanged in `ml/`, `ml/words/`, `legacy/` and
  `public/models/*/v1/`.

The letter v1 model is a 63 -> 256 -> 128 -> 24 MLP (52,376 parameters) over
MediaPipe hand landmarks. The older word v2 model is the supplied 245-class
ONNX classifier (2,687,733 initializer parameters) over 32 frames of 198
features; the frozen 20-word v1 CNN + Transformer artifacts remain under
`public/models/words/v1/` and `ml/words/`. Neither model is retrained or
replaced in this repository; future changes use a new version folder. The
model-only baseline on people outside the training data is still not recorded
(`docs/baseline.md`).

## Word model v4

Open with `?words=v4` for 1,000 signs from [Signo](https://github.com/johnsoni7/ML-Mini_Project), used with permission. Non-commercial use only; see `public/models/words/v4/NOTICE.md`.

## Current word model (replaces earlier v1, v2 and v4 notes)

Default: v3 (250 signs) plus extra words from `public/models/words/v3/addon.json`, trained on ASL Citizen (non-commercial research use only). `?words=250` loads the 250 only. Older model folders were removed.
