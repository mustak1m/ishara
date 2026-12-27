# AGENTS.md — Ishara

Ishara is an **ASL fingerspelling recogniser and English assistant** for a short
help-desk conversation. It is a technical demonstration in ASL, not a general
translator and not Bangla Sign Language. The current web app recognises **24
static letters** and the motion letters J and Z from one hand and **245 isolated word signs** (from the
supplied 245-class Kaggle ONNX artifact) in the browser. J and Z use a rule-based
path rule matcher (`src/recognition/jzMatcher.ts`), not a trained model, and are not
yet measured on real signers. The avatar and speech-to-sign are not implemented.

## Read first

1. `docs/system-design.md` — source of truth for scope, architecture, roadmap
   and the T1–T7 task table. Read it before changing anything.
2. `README.md` — commands and project layout.
3. `docs/baseline.md` — protocol for the model-only baseline that must be
   recorded before later stages start.

Do **one task at a time** from the T1–T7 table. Do not start J/Z,
speech-to-sign or the avatar until T7 is complete **and** a baseline has been
recorded on people outside the training data. The 20-word v1 model, the
245-word v2 model and the site cleanup (removing test/teach) were added at the
user's request; they do not constitute a baseline.

## Hard rules: model and data

- **Do not change model weights, class order or preprocessing. Do not retrain,
  replace or re-export either model.** The v2 word model is the supplied ONNX
  file copied byte-for-byte; it is not converted in this repository. If a new
  model becomes necessary, it gets a new version folder (for example
  `public/models/letters/v2/` or `public/models/words/v3/`); existing version
  folders stay untouched.
- The letter v1 model is 63 → 256 (ReLU) → 128 (ReLU) → 24 (softmax),
  **52,376 parameters**. Class order is exactly:
  `A B C D E F G H I K L M N O P Q R S T U V W X Y` (24 letters; no J, no Z).
- `ishara_letters.json` is the model the website loads. It is
  `np.round(weights, 5)` saved from float32, so JSON values keep float32
  artefacts (for example `-0.21084000170230865` is `-0.21084` in float32).
  Use the numbers as they are; do not "clean" or re-round them. The joblib
  holds full float32 precision and differs from the JSON by at most 5.01e-6.
- Preprocessing must stay identical to the notebook:

  1. Multiply `x` and `z` by the aspect ratio (`width / height`). Training used
     4:3; the browser uses the real video aspect.
  2. Subtract the wrist (point 0) from every point.
  3. Divide by the largest wrist-to-point distance.
  4. Flatten in point order as `x, y, z` → 63 numbers.

  `normalise` returns `null` when the hand size is zero.
- Validate the JSON on load (classes length 24; weights `63×256`, `256×128`,
  `128×24`; biases `256`, `128`, `24`) and show a clear error for a bad file.
- `tests/fixtures.json` generated from the joblib is the letter parity oracle.
  The TypeScript forward pass must match the Python probabilities within
  **0.001** for every case and keep the same class order. Never edit fixtures
  by hand.
- The word **v1** artifact remains frozen under `public/models/words/v1/`
  (`weights.bin` 4,052,816 bytes + `model.json` manifest); it is no longer
  loaded by the site. Its 20 classes were
  `hello thankyou please yes no where who why wait go finish now later
  tomorrow yesterday water drink sick find bye`.
- The active word **v2** artifacts live under `public/models/words/v2/`:
  `words_model.onnx` (supplied, 10,799,694 bytes) and `words_config.json`
  (supplied 245-class list: `TV ... zipper`), plus `model.json` (our manifest
  with hashes, shapes and provenance). The word list is **read from
  `words_config.json` at runtime** and must never be hardcoded in source.
  Supplied notebook/config/model originals are frozen in `ml/words250/`. Do not
  edit or requantise any of these files; `tests/word-artifacts.test.ts` checks
  their hashes, shapes and the untouched v1 hashes.
- The v2 ONNX model takes one float32 input named `features` with shape
  `[1, 32, 198]`, returns one float32 output named `logits` with shape
  `[1, N]` where `N` is the runtime class count (245 for the supplied config),
  and the app applies a numerically stable softmax. `seq=32`, training aspect
  `0.75`, pose points `[0, 11, 12, 13, 14, 15, 16]`, 198 features per frame,
  2,687,733 initializer parameters. The model runs in a Web Worker with
  `onnxruntime-web@1.31.1` (`wasm` build), pinned; the self-hosted wasm/mjs
  runtime lives in `public/ort/` and `tests/word-artifacts.test.ts` checks it.
- Word preprocessing and model maths must stay identical to
  `ml/words250/ishara_words250_kaggle.ipynb` (the only deliberate difference is
  the aspect ratio passed at inference):

  1. Build 49 points x (x, y) per frame: left hand 0–20, right hand 21–41,
     pose `[0, 11, 12, 13, 14, 15, 16]` as points 42–48; missing values are
     NaN. Browser landmarks are unmirrored.
  2. Drop frames without a visible hand; need at least **3** kept frames.
  3. Multiply x by `videoWidth / videoHeight` at runtime (training assumed
     `0.75`), centre on the mean of shoulders 43/44, divide by the mean shoulder
     width (skip frames with a missing shoulder for width).
  4. Resample to **32** frames with `linspace(...).round()` (half-to-even).
  5. Emit **198** features per frame: 98 positions, 2 hand-present flags
     (left/right), then 98 movement values. Movement is 0 unless the point
     was visible in both the current and previous resampled frame.

  `tests/word-fixtures.json` is the v2 parity oracle, generated from the
  supplied ONNX model with `ml/words250/make_word_fixtures.py`; TypeScript must
  match features within 1e-5 and probabilities within **0.001** for every case,
  including non-0.75 video aspects. Never edit it by hand.
- `ml/`, `ml/words/`, `ml/words250/` and `legacy/` hold preserved originals.
  Treat them as **read-only**: do not edit or delete the notebooks, joblib,
  `words_model.pt`, `words_model.onnx`, `words_config.json`,
  `ishara_letters.json` or `ishara.html`. The letter joblib was written by
  **scikit-learn 1.6.1**; load it only in an environment with that version (or
  a deliberately recorded one) and never load joblib files from untrusted
  sources. `ml/words/` and `ml/words250/` also contain export/reference/fixture
  scripts which must not alter the models.
- Test mode, Teach my hand and personal-sample blending/storage have been
  removed from the site. Do not reintroduce `localStorage` samples or
  personal data.

## Word model v3 (default)

`public/models/words/v3/` is the default word model (250 signs); v2 loads with
`?words=v2` and is not cached for offline use. Input preprocessing is
`src/recognition/signFeatures.ts`. Keep its `LICENSE` and `NOTICE.md`. The v2
rules above still apply to v2.

## Reporting and evidence

- **Never report an accuracy figure that was not measured.** Do not repeat the
  old "96%" (it came from a different, smaller model) and do not infer accuracy
  from training loss or a same-person validation split.
- Any future score must state who was tested (people, not frames), the number
  of trials, and the split. Test mode and personal samples no longer exist, so
  do not imply they were involved.
- The word scores recorded in `words_config.json` / `public/models/words/v2/model.json`
  are figures supplied with the Kaggle artifact (its held-out split: 4
  signers, 16,596 recordings; recorded top-1 about 67.5% and top-3 about
  80.7%). If mentioned, label them as the artifact's recorded scores, not as a
  live accuracy measurement of this website or a fresh baseline. The v1 scores
  in `public/models/words/v1/model.json` are likewise supplied artifact figures.
- Say plainly that correctness has not been verified by an ASL-fluent reviewer
  and that the dataset has no documented signer split.

## Code rules

- TypeScript **strict mode**. Avoid `any`; if unavoidable, keep it at the
  boundary and say why.
- Keep `src/recognition/` free of React and browser APIs so it can be unit
  tested in plain Node.
- Add or update Vitest tests with every recognition change: `normalise`,
  letter forward pass, 8-frame averaging, decoder timing, word feature
  extraction/preprocessing, ONNX word parity, word ranking, hands-free capture
  state, sentence tokens/corrections, config/alias parsing, and both tracker
  bindings.
- Per-frame data (landmarks, probability history, decoder state) lives in refs;
  update React state only when the displayed value changes.
- Stop camera tracks and cancel the animation loop on unmount; handle React
  Strict Mode mounting twice.
- Build asset URLs from `import.meta.env.BASE_URL`; never hard-code a root path.
- Add **no dependency without a stated reason**. Runtime dependencies are
  React, `@mediapipe/tasks-vision`, pinned to exactly `0.10.14`, and
  `onnxruntime-web`, pinned to exactly `1.31.1` for the supplied word ONNX
  model. Development: TypeScript, Vite, Vitest. Commit `package-lock.json`.
- Keep changes small and consistent with the surrounding code. No secrets, no
  raw video, no personal captures in Git.

## Behaviour reference

- Letters: average the probabilities of the last **8** frames; take the
  highest. Accept a letter when confidence ≥ **0.7** and the same letter has
  been held for **0.9 s**. Add it once; a repeat needs a change of hand shape.
- No hand for **1.2 s** adds a space, except into an empty text or after an
  existing space.
- Words: the **Letters | Words** switch selects `HolisticLandmarker` (pose and
  both hands) instead of `HandLandmarker`. Capture is hands-free: start when a
  hand appears, stop when the hands drop or stay still for `WORD_PAUSE_LENGTH_MS`
  (currently 650 ms), preprocess the captured frames with the runtime video
  aspect and run the ONNX model once per captured sign. Append the top word to
  the sentence automatically. Words with confidence below
  `WORD_CONFIDENCE_THRESHOLD` (currently 0.6) are underlined; tapping one shows
  the other two top guesses, and choosing one must not block the next sign.
  Undo, Clear and Speak operate on the sentence; Speak reads the whole sentence
  via Web Speech regardless of the letters auto-speak toggle. Clear the
  capture state on mode switch, stop, error or sentence clear. Display aliases:
  `thankyou` → "thank you", `wake` → "wake / awake", `listen` → "listen / hear",
  `look` → "look / see", `mouth` → "mouth / lips", `pen` → "pen / pencil".
  Words mode shows a small debug panel with camera FPS, landmark time and
  model inference time.
- The preview is mirrored with `scaleX(-1)`; landmarks are passed to both
  models unmirrored.
- Keep the screen minimal: no test/teach panels and no long prototype help
  text.

## Commands (Windows / PowerShell)

```powershell
npm install        # Node ^22.12 || ^24 || >=26
npm run dev        # Vite dev server
npm run typecheck  # tsc --noEmit
npm run test       # Vitest, single run
npm run build      # typecheck + production build in dist/
```

Parity fixtures are regenerated only with scikit-learn 1.6.1 (Python 3.12 or
3.13, see `ml/README.md`): `python ml/make_fixtures.py`. Word fixtures use the
supplied v2 ONNX model and Python `onnxruntime`:
`python ml/words250/make_word_fixtures.py`. Neither script retrains anything.
Record any regenerated hashes in the manifest.

For a sub-path deployment, set the Vite base before building, e.g.
`$env:VITE_BASE = '/Ishara/'; npm run build`.

## Layout and task status

```text
ishara/
  AGENTS.md            README.md            docs/system-design.md
  docs/baseline.md     model-only baseline protocol
  .github/workflows/   deploy.yml (T7 GitHub Pages HTTPS deploy)
  scripts/             summarize-baseline.mjs (baseline report summary)
  ml/                  frozen letter notebook, joblib, make_fixtures.py, README
  ml/words/            frozen v1 word notebook, config, weights; wordnet.py + export/fixture scripts
  ml/words250/         frozen supplied v2 notebook, config, PyTorch + ONNX model, fixture generator
  legacy/              frozen ishara.html
  public/models/letters/v1/  frozen model.json, manifest.json
  public/models/words/v1/    frozen v1 weights.bin + model.json (not loaded)
  public/models/words/v2/    active words_model.onnx + words_config.json + manifest
  public/ort/          self-hosted onnxruntime-web wasm runtime + manifest
  public/mediapipe/    self-hosted wasm, hand_landmarker.task, holistic_landmarker.task, manifest
  src/assetUrl.ts      base-URL-aware public asset resolver
  src/offline/         service worker template + registration for offline use
  src/recognition/     types, normalise, mlp, decoder; wordTypes, wordFeatures, wordModel, wordResults, wordCapture, wordSentence, wordSettings
  src/camera/          useCamera.ts, useHandTracker.ts, useHolisticTracker.ts, drawHand.ts
  src/features/sign-to-text/   SignToText.tsx, useLetterModel.ts, useWordModel.ts, wordModel.worker.ts, speech.ts, useSpeechOutput.ts
  tests/               fixtures.json, word-fixtures.json, artifact checks, unit + parity tests
```

| Task | Status |
| --- | --- |
| T1 Vite + React + TS scaffold, layout, Vitest, AGENTS.md | **Done** |
| T2 Copy artifacts, manifest, parity fixtures, artifact tests | **Done** |
| T3 `types.ts` + `normalise.ts` + `mlp.ts`, parity test | **Done** |
| T4 Camera + hand tracker hooks, skeleton overlay | **Done** |
| T5 Decoder + sign-to-text screen | **Done** |
| T6 Test mode + Teach mode | **Removed** at user request (panels, modules, tests and storage deleted) |
| T7 Self-hosted MediaPipe files, HTTPS deploy | **Done**; self-hosted assets + Pages workflow verified locally; two-phone check deferred by owner |
| Offline use (should-have) | **Done**; service worker precaches shell, both models and MediaPipe files; production only |
| Speak aloud (text-to-speech output) | **Done**; default-off button auto-speaks accepted letters via Web Speech API, and Words mode has a Speak button for the sentence; not speech-to-sign |
| Word signs v1 (20 words, supplied Kaggle model) | **Superseded**; frozen artifacts kept untouched under `public/models/words/v1/` and `ml/words/` |
| Word signs v2 (245 words, supplied ONNX model) | **Done**; Holistic tracker + hands-free capture + ONNX Runtime Web worker + sentence/correction UI + debug metrics; parity fixtures pass |
| J and Z, speech-to-sign, avatar | **Unlocked**; J/Z recognition added to Letters mode via handshape gating + fingertip path rules (needs real-camera testing); speech-to-sign and avatar still blocked until separate baseline recorded |

## Current word model (replaces earlier v1, v2 and v4 notes)

Default: v3 (250 signs) plus extra words from `public/models/words/v3/addon.json`, trained on ASL Citizen (non-commercial research use only). `?words=250` loads the 250 only. Older model folders were removed.
