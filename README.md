# Ishara

Ishara is an **ASL fingerspelling and word-sign recogniser** for a short
help-desk conversation. It is a technical demonstration in ASL, not a general
translator and not Bangla Sign Language. Deaf people in Bangladesh mainly use
Bangla Sign Language, so this is presented as a demo using public ASL data.

The web app runs two frozen models in the browser on the device:

- **24 static letters** (A-Y without J or Z) from one hand, using the original
  scikit-learn MLP ported to TypeScript.
- **20 isolated word signs** from the supplied Kaggle PyTorch artifact, using
  MediaPipe holistic landmarks and a TypeScript forward pass. Candidates are
  shown for manual confirmation; nothing is auto-inserted in Words mode.

No video or landmarks leave the device. J and Z, speech-to-sign and the avatar
are not implemented.

## Features

- **Letters:** mirrored camera preview with a hand skeleton overlay, 8-frame
  probability averaging, accept a letter at 0.7 confidence held for 0.9 s, and
  an automatic space after 1.2 s without a hand. Delete, Space and Clear edit
  the text.
- **Words:** a **Letters | Words** switch. Words mode uses the self-hosted
  MediaPipe `HolisticLandmarker` (pose plus both hands), extracts 49 landmarks
  per frame, preprocesses a rolling 2 s window into the notebook's 32 x 198
  tensor, and shows the top three word candidates with confidence. Clicking a
  candidate appends it to the text.
- **Speak aloud:** an optional Web Speech API button, off by default, that
  speaks newly accepted letters and clicked words.
- **Offline:** a production service worker precaches the app shell, both
  models and the self-hosted MediaPipe assets.
- **Removed:** the **Check accuracy (test mode)** panel, **Teach my hand**
  panel and all personal-sample storage or blending code. The site no longer
  collects or stores samples in `localStorage`.

The `words_config.json` artifact records held-out scores from its Kaggle split
(4 unseen signers, 1,362 test recordings). Those are supplied artifact figures,
not a live accuracy measurement of this website, and correctness has not been
verified by an ASL-fluent reviewer. See `AGENTS.md` for reporting rules.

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

Word model (v1, frozen):

- `ml/words/words_model.pt` and `ml/words/words_config.json` - unchanged
  supplied originals. Classes in order: `hello, thankyou, please, yes, no,
  where, who, why, wait, go, finish, now, later, tomorrow, yesterday, water,
  drink, sick, find, bye`.
- `ml/words/ishara_words_kaggle.ipynb` - unchanged supplied training notebook.
- `ml/words/wordnet.py` - reference architecture and preprocessing mirroring
  the notebook, used only for export and fixtures.
- `public/models/words/v1/weights.bin` and `model.json` - exported float32
  little-endian state dict plus manifest with tensor shapes, names, offsets,
  hashes and supplied config scores. The PyTorch model is not changed; the
  browser runs the same architecture in TypeScript.
- `tests/word-fixtures.json` - 4 seeded PyTorch parity cases containing raw
  frames, expected 32 x 198 features and expected 20-class probabilities.

Regeneration scripts in `ml/words/` (`export_word_model.py`,
`make_word_fixtures.py`) use PyTorch and do not train or alter either model.
`npm run test` checks artifact hashes, shapes, manifests and parity: TypeScript
matches PyTorch within 0.001 on every word fixture, and the letter model matches
the joblib within 0.001 on every letter fixture.

## Recognition core

`src/recognition/` contains no React or browser API imports, so it runs in
plain Node tests.

- `types.ts`, `normalise.ts`, `mlp.ts` - frozen letter model validation,
  63-feature preprocessing and MLP forward pass.
- `decoder.ts` - letter smoothing, timing, hold-to-accept and text editing.
- `wordTypes.ts`, `wordFeatures.ts`, `wordModel.ts`, `wordResults.ts` - frozen
  word class order and validation, raw 49-point frame extraction, notebook
  preprocessing/features, TypeScript Transformer-CNN forward pass, and top-3
  ranking/smoothing helpers.

Word feature recipe (must stay identical to the notebook):

1. Each frame has 49 points x (x, y): left hand 0-20, right hand 21-41, pose
   indices `[0, 11, 12, 13, 14, 15, 16]` as points 42-48; missing points are
   NaN.
2. Drop frames without a visible hand; need at least 3 frames.
3. Scale x by 0.75, centre on the two shoulders, divide by mean shoulder width.
4. Resample to 32 frames with `linspace(...).round()` (ties to even).
5. Emit 198 features per frame: 98 positions, 2 hand-present flags and 98
   movement values.

Word output is averaged over the last 4 inference vectors and the top 3
classes are offered as buttons. `thankyou` is displayed as "thank you" while
the model class stays `thankyou`.

## Camera and tracking

- `src/camera/useCamera.ts` - owns the `getUserMedia` stream and stops every
  track on stop/unmount.
- `src/camera/useHandTracker.ts` - loads `HandLandmarker` (letters, one hand)
  in VIDEO mode, runs one `requestAnimationFrame` loop while enabled, and
  draws the skeleton overlay.
- `src/camera/useHolisticTracker.ts` - lazily loads `HolisticLandmarker`
  (words, pose plus both hands), draws both hand skeletons, and cleans up its
  loop on stop/unmount.
- `src/camera/drawHand.ts` - pure canvas skeleton drawing for one or two hands.
- `useLetterModel.ts` / `useWordModel.ts` - fetch and validate assets relative
  to `import.meta.env.BASE_URL`, ignore aborted Strict Mode requests, and
  expose retry controls.
- `SignToText.tsx` - wires the camera, trackers, models, word candidates, text
  controls and speech output. Per-frame data stays in refs; React state is
  updated only when displayed values change.

MediaPipe wasm and task files are self-hosted under `public/mediapipe/`:
`hand_landmarker.task` for letters and `holistic_landmarker.task` for words,
both from `@mediapipe/tasks-vision@0.10.14` with SHA-256 entries in
`public/mediapipe/manifest.json`.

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
`ml/README.md`): `python ml/make_fixtures.py`. Word fixtures require PyTorch:
`python ml/words/make_word_fixtures.py`. Neither script retrains anything.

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
  ml/words/                      frozen word notebook/config/model + export scripts
  legacy/                        frozen ishara.html prototype
  public/models/letters/v1/      frozen letter model.json + manifest.json
  public/models/words/v1/        exported word weights.bin + model.json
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
MediaPipe hand landmarks. The word v1 model is a 1D-CNN + Transformer encoder
(1,013,204 float parameters) over 32 frames of 198 features. Neither model is
retrained or replaced in this repository; future changes use a new version
folder. The model-only baseline on people outside the training data is still
not recorded (`docs/baseline.md`).
