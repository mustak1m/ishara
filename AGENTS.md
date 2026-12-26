# AGENTS.md — Ishara

Ishara is an **ASL fingerspelling recogniser and English assistant** for a short
help-desk conversation. It is a technical demonstration in ASL, not a general
translator and not Bangla Sign Language. The current web app recognises **24
static letters** from one hand and **20 isolated word signs** (from the
supplied Kaggle PyTorch artifact) in the browser. J, Z, the avatar and
speech-to-sign are not implemented.

## Read first

1. `docs/system-design.md` — source of truth for scope, architecture, roadmap
   and the T1–T7 task table. Read it before changing anything.
2. `README.md` — commands and project layout.
3. `docs/baseline.md` — protocol for the model-only baseline that must be
   recorded before later stages start.

Do **one task at a time** from the T1–T7 table. Do not start J/Z,
speech-to-sign or the avatar until T7 is complete **and** a baseline has been
recorded on people outside the training data. The 20-word v1 model and the
site cleanup (removing test/teach) were added at the user's request; they do
not constitute a baseline.

## Hard rules: model and data

- **Do not change model weights, class order or preprocessing. Do not retrain,
  replace or convert either model** (no ONNX, no TensorFlow.js, no Python
  server). Exporting the frozen PyTorch tensors to the browser binary is a
  format export only, not a retrain. If a new model becomes necessary, it gets
  a new version folder (for example `public/models/letters/v2/` or
  `public/models/words/v2/`); v1 stays untouched.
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
- The word v1 artifact is frozen under `public/models/words/v1/`
  (`weights.bin` 4,052,816 bytes + `model.json` manifest). Class order is
  exactly: `hello thankyou please yes no where who why wait go finish now later
  tomorrow yesterday water drink sick find bye` (20 classes). The model is
  `seq=32`, `aspect=0.75`, pose points `[0, 11, 12, 13, 14, 15, 16]`, 198
  features per frame, **1,013,204 float parameters** (pos + stem + 2 conv
  blocks with folded BatchNorm + 2 Transformer encoder layers + head). Do not
  edit or re-quantise these files; `tests/word-artifacts.test.ts` checks their
  hashes and shapes.
- Word preprocessing and model maths must stay identical to
  `ml/words/ishara_words_kaggle.ipynb` / `ml/words/wordnet.py`:

  1. Build 49 points x (x, y) per frame: left hand 0–20, right hand 21–41,
     pose `[0, 11, 12, 13, 14, 15, 16]` as points 42–48; missing values are
     NaN. Browser landmarks are unmirrored.
  2. Drop frames without a visible hand; need at least **3** kept frames.
  3. Multiply x by 0.75, centre on the mean of shoulders 43/44, divide by the
     mean shoulder width (skip frames with a missing shoulder for width).
  4. Resample to **32** frames with `linspace(...).round()` (half-to-even).
  5. Emit **198** features per frame: 98 positions, 2 hand-present flags
     (left/right), then 98 movement values. Movement is 0 unless the point
     was visible in both the current and previous resampled frame.

  `tests/word-fixtures.json` generated from the frozen PyTorch model is the
  word parity oracle; TypeScript must match features within 1e-5 and
  probabilities within **0.001** for every case. Never edit it by hand.
- `ml/`, `ml/words/` and `legacy/` hold preserved originals. Treat them as
  **read-only**: do not edit or delete the notebooks, joblib, `words_model.pt`,
  `words_config.json`, `ishara_letters.json` or `ishara.html`. The letter
  joblib was written by **scikit-learn 1.6.1**; load it only in an environment
  with that version (or a deliberately recorded one) and never load joblib
  files from untrusted sources. `ml/words/` also contains export/reference
  scripts (`wordnet.py`, `export_word_model.py`, `make_word_fixtures.py`)
  which must not alter the model.
- Test mode, Teach my hand and personal-sample blending/storage have been
  removed from the site. Do not reintroduce `localStorage` samples or
  personal data.

## Reporting and evidence

- **Never report an accuracy figure that was not measured.** Do not repeat the
  old "96%" (it came from a different, smaller model) and do not infer accuracy
  from training loss or a same-person validation split.
- Any future score must state who was tested (people, not frames), the number
  of trials, and the split. Test mode and personal samples no longer exist, so
  do not imply they were involved.
- The word scores recorded in `words_config.json` / `public/models/words/v1/model.json`
  are figures supplied with the Kaggle artifact (its held-out split: 4
  signers, 1,362 recordings). If mentioned, label them as the artifact's
  recorded scores, not as a live accuracy measurement of this website or a
  fresh baseline.
- Say plainly that correctness has not been verified by an ASL-fluent reviewer
  and that the dataset has no documented signer split.

## Code rules

- TypeScript **strict mode**. Avoid `any`; if unavoidable, keep it at the
  boundary and say why.
- Keep `src/recognition/` free of React and browser APIs so it can be unit
  tested in plain Node.
- Add or update Vitest tests with every recognition change: `normalise`,
  letter forward pass, 8-frame averaging, decoder timing, word feature
  extraction/preprocessing, word forward pass parity, word ranking/smoothing,
  and both tracker bindings.
- Per-frame data (landmarks, probability history, decoder state) lives in refs;
  update React state only when the displayed value changes.
- Stop camera tracks and cancel the animation loop on unmount; handle React
  Strict Mode mounting twice.
- Build asset URLs from `import.meta.env.BASE_URL`; never hard-code a root path.
- Add **no dependency without a stated reason**. Runtime dependencies are React
  and `@mediapipe/tasks-vision`, pinned to exactly `0.10.14`. Development:
  TypeScript, Vite, Vitest. Commit `package-lock.json`.
- Keep changes small and consistent with the surrounding code. No secrets, no
  raw video, no personal captures in Git.

## Behaviour reference

- Letters: average the probabilities of the last **8** frames; take the
  highest. Accept a letter when confidence ≥ **0.7** and the same letter has
  been held for **0.9 s**. Add it once; a repeat needs a change of hand shape.
- No hand for **1.2 s** adds a space, except into an empty text or after an
  existing space.
- Words: the **Letters | Words** switch selects `HolisticLandmarker` (pose and
  both hands) instead of `HandLandmarker`. Extract raw frames continuously,
  keep a rolling ~2 s window, preprocess and run the word model about every
  250 ms (after inference completes). Average the last **4** word probability
  vectors, show the **top 3** candidates with confidence, and append a word
  only when the user clicks a candidate. Clear the per-mode window on mode
  switch, stop, error, or after adding a word. `thankyou` displays as
  "thank you".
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
frozen PyTorch model: `python ml/words/make_word_fixtures.py`. Neither script
retrains anything. Record any regenerated hashes in the manifest.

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
  ml/words/            frozen word notebook, config, weights; wordnet.py + export/fixture scripts
  legacy/              frozen ishara.html
  public/models/letters/v1/  frozen model.json, manifest.json
  public/models/words/v1/    exported weights.bin + model.json
  public/mediapipe/    self-hosted wasm, hand_landmarker.task, holistic_landmarker.task, manifest
  src/assetUrl.ts      base-URL-aware public asset resolver
  src/offline/         service worker template + registration for offline use
  src/recognition/     types, normalise, mlp, decoder; wordTypes, wordFeatures, wordModel, wordResults
  src/camera/          useCamera.ts, useHandTracker.ts, useHolisticTracker.ts, drawHand.ts
  src/features/sign-to-text/   SignToText.tsx, useLetterModel.ts, useWordModel.ts, speech.ts, useSpeechOutput.ts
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
| Speak aloud (text-to-speech output) | **Done**; default-off button speaks each accepted letter/clicked word via Web Speech API; not speech-to-sign |
| Word signs v1 (20 words, supplied Kaggle model) | **Done**; Holistic tracker + TypeScript forward pass + top-3 manual candidates; parity fixtures pass |
| J and Z, speech-to-sign, avatar | Blocked until baseline recorded |
