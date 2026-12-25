# AGENTS.md — Ishara

Ishara is an **ASL fingerspelling recogniser and English assistant** for a short
help-desk conversation. It is a technical demonstration in ASL, not a general
translator and not Bangla Sign Language. The current web app is a port of a
working single-page prototype (`ishara.html`) that recognises **24 static
letters** from one hand in the browser.

## Read first

1. `docs/system-design.md` — source of truth for scope, architecture, roadmap
   and the T1–T7 task table. Read it before changing anything.
2. `README.md` — commands and project layout.
3. `docs/baseline.md` — protocol for the model-only baseline that must be
   recorded before later stages start.

Do **one task at a time** from the T1–T7 table. Do not start J/Z, word signs,
speech-to-sign or the avatar until T7 is complete **and** a baseline has been
recorded on people outside the training data.

## Hard rules: model and data

- **Do not change model weights, class order or preprocessing. Do not retrain,
  replace or convert the model** (no ONNX, no TensorFlow.js, no Python server).
  If a new model becomes necessary, it gets a new version folder (for example
  `public/models/letters/v2/`); v1 stays untouched.
- The v1 model is 63 → 256 (ReLU) → 128 (ReLU) → 24 (softmax), **52,376
  parameters**. Class order is exactly:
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
- `tests/fixtures.json` generated from the joblib is the parity oracle. The
  TypeScript forward pass must match the Python probabilities within **0.001**
  for every case and keep the same class order. Never edit fixtures by hand.
- `ml/` and `legacy/` hold preserved originals. Treat them as **read-only**:
  do not edit or delete `ishara_train_and_export.ipynb`, the joblib, the JSON or
  `ishara.html`. The joblib was written by **scikit-learn 1.6.1**; load it only
  in an environment with that version (or a deliberately recorded one) and
  never load joblib files from untrusted sources.
- Personal samples ("Teach my hand") stay in the user's browser
  (`localStorage`). Never commit, upload or log them.

## Reporting and evidence

- **Never report an accuracy figure that was not measured.** Do not repeat the
  old "96%" (it came from a different, smaller model) and do not infer accuracy
  from training loss or a same-person validation split.
- Any future score must state who was tested (people, not frames), the number
  of trials, and whether personal samples or test mode were involved.
- Say plainly that correctness has not been verified by an ASL-fluent reviewer
  and that the dataset has no documented signer split.

## Code rules

- TypeScript **strict mode**. Avoid `any`; if unavoidable, keep it at the
  boundary and say why.
- Keep `src/recognition/` free of React and browser APIs so it can be unit
  tested in plain Node.
- Add or update Vitest tests with every recognition change: `normalise`,
  forward pass, 8-frame averaging, decoder timing, personal-sample blend.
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

## Behaviour reference (from the prototype)

- Average the probabilities of the last **8** frames (scores computed after the
  personal-sample blend); take the highest.
- Accept a letter when confidence ≥ **0.7** and the same letter has been held
  for **0.9 s**. Add it once; a repeat needs a change of hand shape.
- No hand for **1.2 s** adds a space, except into an empty text or after an
  existing space.
- "Teach my hand": 40 samples per letter; the nearest sample within Euclidean
  distance **0.45** blends probabilities as `0.4 × model + 0.6` on that letter.
  This personalises; it never retrains the model.
- Test mode: 24 letters in random order, 4 s each, majority of the final second.
  The prototype applies taught samples in test mode when they exist; the
  design's T6 requires test mode with personal samples **off by default**, so
  make that explicit in the UI and in the reported score.
- The preview is mirrored; landmarks are passed to the model unmirrored.
  Visibly, the single preview canvas draws the mirrored video frame and the
  hand skeleton together so the overlay stays on the hand regardless of CSS or
  browser video scaling.

## Commands (Windows / PowerShell)

```powershell
npm install        # Node ^22.12 || ^24 || >=26
npm run dev        # Vite dev server
npm run typecheck  # tsc --noEmit
npm run test       # Vitest, single run
npm run build      # typecheck + production build in dist/
```

Parity fixtures are regenerated only with scikit-learn 1.6.1 (Python 3.12 or
3.13, see `ml/README.md`): `python ml/make_fixtures.py`. It does not retrain
anything. Record any regenerated hashes in the manifest.

For a sub-path deployment, set the Vite base before building, e.g.
`$env:VITE_BASE = '/Ishara/'; npm run build`.

## Layout and task status

```text
ishara/
  AGENTS.md            README.md            docs/system-design.md
  docs/baseline.md     model-only baseline protocol
  .github/workflows/   deploy.yml (T7 GitHub Pages HTTPS deploy)
  scripts/             summarize-baseline.mjs (baseline report summary)
  ml/                  frozen notebook, joblib, make_fixtures.py, README
  legacy/              frozen ishara.html
  public/models/letters/v1/  frozen model.json, manifest.json
  public/mediapipe/    self-hosted wasm, hand_landmarker.task, manifest (T7)
  src/assetUrl.ts      base-URL-aware public asset resolver (T7)
  src/offline/         service worker template + registration for offline use
  src/recognition/     types.ts, normalise.ts, mlp.ts (T3); decoder.ts (T5); personal.ts, testMode.ts (T6)
  src/camera/          useCamera.ts, useHandTracker.ts, drawHand.ts (T4)
  src/features/sign-to-text/   SignToText.tsx, useLetterModel.ts, speech.ts, useSpeechOutput.ts (T5, T6, TTS)
  src/features/test-mode/      TestModePanel, TeachMyHandPanel, personalStorage, usePersonalSamples, testReport, download (T6)
  tests/               fixtures.json, model-artifacts.test.ts, unit tests, parity.test.ts, baselineSummary.test.ts
```

| Task | Status |
| --- | --- |
| T1 Vite + React + TS scaffold, layout, Vitest, AGENTS.md | **Done** |
| T2 Copy artifacts, manifest, parity fixtures, artifact tests | **Done** |
| T3 `types.ts` + `normalise.ts` + `mlp.ts`, parity test | **Done** |
| T4 Camera + hand tracker hooks, skeleton overlay | **Done** |
| T5 Decoder + sign-to-text screen | **Done** |
| T6 Test mode + Teach mode | **Done** |
| T7 Self-hosted MediaPipe files, HTTPS deploy | **Done**; self-hosted assets + Pages workflow verified locally; two-phone check deferred by owner |
| Offline use (should-have) | **Done**; service worker precaches shell, model and MediaPipe files; production only |
| Speak aloud (text-to-speech output) | **Done**; default-off button speaks each accepted letter via Web Speech API; not speech-to-sign |
| J and Z, word signs, speech-to-sign, avatar | Blocked until T7 + baseline |
