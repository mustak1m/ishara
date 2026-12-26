# Ishara: system design

## 1. Status, scope and priorities

Ishara is an **American Sign Language (ASL) and English assistant**. The React website now recognises **24 static letters** and **245 isolated word signs** in the browser. J and Z, speech-to-sign and the avatar are still to be built; the old test mode and Teach my hand features were removed at the user's request.

| Item | Status |
| --- | --- |
| Colab training notebook (`ishara_train_and_export.ipynb`) | **Done** |
| 24-letter classifier trained on the Hugging Face ASLNow data | **Done** |
| `ishara.html` demo with live camera and hand lines | **Done**; reported as working pretty good |
| `ishara_letters.json` and `ishara_letters.joblib` exports | **Done** |
| Recorded accuracy on people outside the training data | **Not done** |
| React + TypeScript + Vite website | **Done** (T1-T7, offline, speak aloud) |
| Word signs v1 (20 words, supplied Kaggle PyTorch artifact) | **Superseded**; frozen artifacts kept untouched, no longer loaded |
| Word signs v2 (245 words, supplied Kaggle ONNX artifact) | **Done**; Holistic tracker + hands-free capture + ONNX Runtime Web worker + sentence/correction UI |
| Test mode and Teach my hand | **Removed** at user request |
| J and Z | Planned |
| Speech-to-sign, then avatar | Planned |

Priority order: sign-to-text letters and words on the website, J and Z, larger vocabulary, speech-to-sign, avatar.

### Vision and scope

A Deaf person and a hearing person should be able to finish a short task and both know they were understood. The target setting is a help desk. ASL has its own word order and facial grammar, so Ishara does not claim general translation.

Deaf people in Bangladesh mainly use Bangla Sign Language. Present this version as a technical demonstration in ASL.

- **Must have:** letters, a small word vocabulary with confirmation, English speech or text input, avatar playback of reviewed signs, fingerspelling.
- **Should have:** offline use (built); a practice mode (the old test mode was removed at the user's request).
- **Not in this project:** free continuous translation, generated photoreal video, accounts, medical or legal use.
- **Users:** a signer, a hearing person who needs no training, and an ASL-fluent reviewer (still to be recruited).

## 2. Research basis

Accuracy on new people is the real test. A related Bangla benchmark fell from 94–99% with familiar signers to [61–79% on unseen ones](https://github.com/imranrimon/BdSLW-SI-Bench).

| Dataset | Contents | Terms and cautions | Use |
| --- | --- | --- | --- |
| [ASLNow](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) | Hand landmarks for letters, several participants | MIT; no signer split documented | **Used** to train the current model |
| Team captures | Letters from your own hands | Written consent | Unseen-signer test |
| [ASL-HG](https://github.com/anshmehta26/CS-4701-ASL-Translator) | Letter images, 10 signers | Check terms | Possible extra test set |
| Google ISLR, PopSign, FSboard | 250 signs; continuous fingerspelling | [Listed as CC BY 4.0](https://github.com/juleshenry/marionet/issues/33) by a third party; confirm | J, Z and word stages |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/datasheet/) | 2,731 signs, 52 signers | Research-use licence | Larger vocabulary |

- [sign.mt](https://arxiv.org/pdf/2310.05064) shows a modular speech-to-sign pipeline, and an [open gloss-to-pose baseline](https://arxiv.org/abs/2305.17714) shows the dictionary approach.
- [Frequent fingerspelling tires users](https://aclanthology.org/2025.wmt-1.4.pdf), so letters cannot replace a word vocabulary.
- Graphical avatars have been [criticised by Deaf users for stiffness and poor expression](https://arxiv.org/pdf/2610.00881).

## 3. Requirements and architecture

Ishara is a static web app. Camera processing and classification run on the device. The letter and word pipelines, hands-free word capture and sentence correction are built; speech-to-sign and the avatar remain planned.

```mermaid
flowchart TB
  A["Phone or webcam camera"]
  subgraph S2T["Sign to text: built"]
    A --> B["MediaPipe HandLandmarker"] --> C["63 features"] --> D["MLP letter classifier"] --> E["Smoothing and hold to accept"]
    A --> K["MediaPipe HolisticLandmarker"] --> L["32 x 198 features"] --> M["Word classifier (ONNX Runtime Web)"] --> N["Hands-free capture; top word auto-appended; top 3 for correction"]
  end
  subgraph S2S["Speech-to-sign: planned"]
    F["Microphone or keyboard"] --> G["Speech to text"] --> H["Edit, then match phrases"] --> I["Avatar player"]
  end
  E --> J["Conversation screen: built"]
  N --> J
  I --> J
```

### Requirements

These are targets, not measured results.

| Area | Target |
| --- | --- |
| Recognition, unseen signers | Letters: top 1 at least 75%, top 3 at least 90% |
| Idle or unknown hand shape | Not turned into text (**not yet met**) |
| Time to accept a held letter | About 1 second |
| Frame rate | At least 15 fps on a mid-range phone |
| Privacy | No video leaves the device; speech audio leaves only if the screen says so |
| Offline | Sign-to-text works after first load (**built** in production) |
| Avatar | At least 30 fps; clips approved by the ASL reviewer |

### Target conversation (planned)

1. The hearing person speaks or types, fixes the transcript and presses Show. The avatar signs it with English captions.
2. The signer fingerspells or signs. Letters build words; word signs show three candidates to confirm.
3. The signer presses Done and the text is shown large.

## 4. Recognition pipeline as built

`camera → HandLandmarker → 63 features → MLP → smoothing → text`
`camera → HolisticLandmarker → capture → 32 x 198 features → ONNX word model → top word appended; alternatives for correction`

The first design proposed Holistic landmarks, a PyTorch model and ONNX for letters. The **letter** system uses **MediaPipe HandLandmarker, a scikit-learn multilayer perceptron (MLP) and plain JavaScript maths**. The **word** system uses **MediaPipe HolisticLandmarker and the supplied 245-class ONNX model** running in-browser with `onnxruntime-web@1.31.1` inside a Web Worker, with self-hosted wasm files. The 20-word v1 model (supplied PyTorch artifacts, TypeScript forward pass) remains frozen under `public/models/words/v1/` and `ml/words/` but is no longer loaded.

### Camera and landmarks

- `getUserMedia`, ideally 640×480, front camera. The preview is mirrored; both models read unmirrored coordinates.
- `@mediapipe/tasks-vision` 0.10.14, HandLandmarker `float16/1`, video mode, one hand. It returns 21 points (x, y, z) for letters.
- Words mode lazily loads HolisticLandmarker `float16/1` in video mode with the self-hosted `holistic_landmarker.task`; it returns pose landmarks (indices `[0, 11, 12, 13, 14, 15, 16]` used), plus left and right hands (21 points each). Both hand skeletons are drawn.

### Preprocessing

This must be identical in training and in the browser.

1. Multiply x and z by the aspect ratio (width ÷ height). Training assumes 4:3 because the dataset does not record it; the browser uses the real video size.
2. Subtract the wrist (point 0) from every point.
3. Divide by the largest wrist-to-point distance.
4. Flatten in point order as x, y, z: 63 numbers.

Word preprocessing (must match `ml/words250/ishara_words250_kaggle.ipynb`; the browser uses the live video aspect ratio in step 3):

1. Each frame is 49 points × (x, y): left hand 0–20, right hand 21–41, pose `[0, 11, 12, 13, 14, 15, 16]` as 42–48; missing points are NaN.
2. Drop frames without a visible hand; require at least 3 kept frames.
3. Multiply x by the aspect ratio (`videoWidth / videoHeight` in the browser; training assumed 0.75), centre on the mean of shoulder points 43/44, divide by mean shoulder width (frames missing a shoulder are skipped for the width mean).
4. Resample to 32 frames with `np.linspace(...).round()` (half-to-even).
5. Emit 198 features per frame: 98 positions, 2 hand-present flags (left/right), 98 movement values (current minus previous resampled position when the point was visible in both, otherwise 0).

### Letter model

| Property | Value |
| --- | --- |
| Layers | 63 → 256 (ReLU) → 128 (ReLU) → 24 (softmax) |
| Parameters | 52,376 |
| Classes | A–Y without J |
| Split | 85/15, stratified by letter, random (same people on both sides) |
| Augmentation | Mirroring, 3D rotations (±0.25–0.3 rad), horizontal stretch 0.85–1.15, jitter 0.015 |
| Training | alpha 0.0001, batch 256, 50 iterations, no early stopping, seed 0 |

**Evaluation so far:** no score for this model has been recorded on people outside the training data. The 96% seen earlier came from a smaller, first model on a random split, so do not report it for this one.

### Word model (v2, from supplied Kaggle ONNX artifacts)

| Property | Value |
| --- | --- |
| Classes | 245, read at runtime from `public/models/words/v2/words_config.json` (never hardcoded) |
| Input | `features`, float32 `[1, 32, 198]`; `seq=32`, training aspect 0.75, pose points `[0, 11, 12, 13, 14, 15, 16]` |
| Output | `logits`, float32 `[1, 245]`; app applies numerically stable softmax |
| Architecture | linear stem → 3 residual 1D conv blocks (kernel 5) → positional embedding → 3 Transformer encoder layers (256 dim, 4 heads, FF 512) → mean pool → LayerNorm → linear head |
| Parameters | 2,687,733 initializers |
| Browser runtime | `onnxruntime-web@1.31.1` wasm build in a Web Worker, `numThreads=1`, self-hosted runtime under `public/ort/`; no CDN |
| Artifacts | `public/models/words/v2/words_model.onnx` + `words_config.json` + `model.json`; originals frozen in `ml/words250/` |

The supplied `words_config.json` records the artifact's held-out split figures (4 signers, 16,596 test recordings; recorded top-1 about 67.5% and top-3 about 80.7%). They are not a fresh site measurement and correctness has not been verified by an ASL-fluent reviewer.

### From frames to text

- Letters: average the probabilities of the last 8 frames; accept a letter at 0.7 confidence or more, held for 0.9 s; a repeat needs a change of hand shape; no hand for 1.2 s adds a space. Delete, Space and Clear are buttons.
- Words: **Letters | Words** switch; capture starts when a hand appears and completes when the hand drops or stays still for `WORD_PAUSE_LENGTH_MS` (650 ms). The captured frames are preprocessed once with the runtime video aspect and run through the ONNX model once per sign. The top word is appended automatically to the sentence. Words below `WORD_CONFIDENCE_THRESHOLD` (0.6) are underlined; tapping one shows the other two top guesses, and selecting one corrects that word without blocking the next sign. Undo, Clear and Speak operate on the sentence; Speak reads the full sentence via Web Speech regardless of the letters auto-speak toggle. A debug panel shows camera FPS, landmark time and model inference time. Display aliases: `thankyou` → "thank you", `wake` → "wake / awake", `listen` → "listen / hear", `look` → "look / see", `mouth` → "mouth / lips", `pen` → "pen / pencil".
- Speak aloud (Web Speech API, off by default) auto-speaks accepted letters; Words mode has its own Speak button.
- Test mode and Teach my hand were removed, along with personal-sample blending and `localStorage` storage.

### Known limitations

- Letters always choose one of 24 classes when a hand is visible; only confidence/hold thresholds filter it.
- Words always choose one of the runtime classes; there is no dedicated "not a sign" class, so non-sign motion can still be predicted. Hands-free capture and low-confidence correction reduce but do not eliminate mistakes.
- No J or Z, no continuous translation, one hand only for letters.
- The 8-frame letter window lasts longer on slow phones; word inference uses wasm in a worker and may still be slow on low-end phones.
- M, N, S, T, A and E are likely letter confusions (not yet measured).

## 5. Model artifacts

| Artifact | Contents | Production role |
| --- | --- | --- |
| `ishara_letters.json` | `classes` (letters), `weights` (3 matrices, input × output), `biases`; 5 decimals | **Loaded by the website** |
| `ishara_letters.joblib` | scikit-learn model; its classes are numbers 0–23 that index the letter list | Offline reference for tests only |
| `ishara_train_and_export.ipynb` | Data loading, training, page export | Source of truth for preprocessing and training |
| `ishara.html` | Demo with the weights embedded | Behaviour reference during the port |
| `ml/words250/words_model.onnx` + `words_config.json` | Frozen supplied 245-class ONNX model and runtime config | Source of truth for the active word model |
| `ml/words250/ishara_words250_kaggle.ipynb` | Supplied word training notebook and evaluation | Reference for word preprocessing and architecture |
| `ml/words250/words_model.pt` | Supplied PyTorch checkpoint | Provenance only; not loaded by the site |
| `public/models/words/v2/{words_model.onnx, words_config.json, model.json}` | Supplied ONNX bytes + runtime word list + our hash/provenance manifest | **Loaded by the website in Words mode** |
| `public/ort/{ort-wasm-simd-threaded.mjs,.wasm,manifest.json}` | Self-hosted `onnxruntime-web@1.31.1` wasm runtime and hashes | **Loaded by the word worker** |
| `ml/words/` + `public/models/words/v1/` | Frozen 20-word v1 artifacts from the earlier supplied PyTorch model | Kept untouched; not loaded by the current site |
| `tests/word-fixtures.json` | 4 v2 parity cases at varied aspects (frames, 32 x 198 features, logits, 245-class probabilities) | Parity oracle for preprocessing and ONNX runtime |

Check once that the JSON shapes are 63×256, 256×128 and 128×24, so the files come from the current notebook. Record the scikit-learn version used; joblib files are not safe across versions, and never load one from an untrusted source.

**Do not retrain or replace either model** unless a recorded test shows a need, such as unseen-signer results below target or a repeated confusion that thresholds cannot fix. A new model gets a new version folder; existing versions stay untouched. The v2 ONNX file is the supplied artifact copied byte-for-byte (not converted here). Word fixture generation uses Python `onnxruntime` with the frozen ONNX model and does not retrain anything.

## 6. React + TypeScript + Vite integration

Port the maths to TypeScript and load the JSON as a static file.

| Option | Verdict |
| --- | --- |
| TypeScript forward pass (letters) | **Choose.** The same maths already runs in the demo; no conversion or extra runtime |
| ONNX Runtime Web (v2 words) | **Choose for the supplied ONNX word model.** Runs the supplied file unchanged in a worker with self-hosted wasm |
| TypeScript forward pass (v1 words) | **Superseded.** The frozen v1 tensors remain untouched but are no longer loaded |
| TensorFlow.js | Rejected. Conversion with no benefit |
| Python server using joblib/ONNX | Rejected. Adds hosting and delay, and sends data off the device |
| Embed `ishara.html` in a frame | Rejected. Hard to test or extend |

### Project layout

```text
ishara/
  AGENTS.md
  docs/system-design.md
  ml/                    letter notebook, joblib, make_fixtures.py
  ml/words/              frozen v1 word notebook, config, weights, wordnet.py, export/fixture scripts
  ml/words250/           supplied v2 notebook, config, PyTorch + ONNX model, fixture generator
  legacy/ishara.html
  public/models/letters/v1/{model.json, manifest.json}
  public/models/words/v1/{model.json, weights.bin}
  public/models/words/v2/{words_model.onnx, words_config.json, model.json}
  public/ort/            onnxruntime-web wasm runtime + manifest
  public/mediapipe/      wasm files, hand_landmarker.task, holistic_landmarker.task
  src/
    recognition/         types, normalise, mlp, decoder; wordTypes, wordFeatures, wordModel, wordResults, wordCapture, wordSentence, wordSettings
    camera/              useCamera.ts, useHandTracker.ts, useHolisticTracker.ts, drawHand.ts
    features/sign-to-text/
    offline/
  tests/                 fixtures.json, word-fixtures.json, parity tests, unit tests
```

### Module contracts

```ts
type Landmark = { x: number; y: number; z: number };
type LetterModel = { classes: string[]; weights: number[][][]; biases: number[][] };

normalise(points: Landmark[], aspect: number): Float32Array | null;
predict(model: LetterModel, features: Float32Array): number[];
step(state: DecoderState, probs: number[] | null, nowMs: number):
  { state: DecoderState; accepted?: string; confidence: number };

extractWordFrame(source): Float32Array;                 // 49 x (x, y), NaN missing
prepareWordWindow(frames, aspect): Float32Array | null; // 32 x 198 features
softmaxLogits(logits, expectedCount?): number[];        // 245 probabilities in config order
rankWordCandidates(probs, words, count = 3): WordCandidate[];
stepWordCapture(state, frameInput, options): { state, completed, capturing };
```

- Keep `recognition/` free of React and browser APIs so it can be unit tested.
- Keep per-frame data in refs; update React state only when the shown value changes.
- Stop camera tracks and the animation loop on unmount. Handle React Strict Mode mounting twice.
- Check the JSON shapes on load and show a clear error for a bad file.
- `manifest.json` holds version, classes, feature recipe, training data, scores and file hash.
- Build asset URLs from `import.meta.env.BASE_URL`.

### Parity fixtures

This runs locally or in Colab and does not retrain. Save it as `ml/make_fixtures.py`.

```python
import json, joblib, numpy as np
model = joblib.load("ishara_letters.joblib")
L = list("ABCDEFGHIKLMNOPQRSTUVWXY")
def normalise(points, aspect):
    p = np.array(points, dtype=np.float32)
    p[:, 0] *= aspect; p[:, 2] *= aspect
    p -= p[0]
    return (p / np.linalg.norm(p, axis=1).max()).ravel()
rng, cases = np.random.default_rng(0), []
for aspect in (4/3, 16/9, 3/4):
    for _ in range(10):
        raw = rng.random((21, 3))
        x = normalise(raw, aspect)
        cases.append({"raw": raw.tolist(), "aspect": aspect, "features": x.tolist(),
                      "proba": model.predict_proba(x[None])[0].tolist()})
json.dump({"classes": [L[i] for i in model.classes_], "cases": cases},
          open("fixtures.json", "w"))
```

Tests pass when class order matches and every TypeScript probability is within 0.001. `ml/words250/make_word_fixtures.py` similarly records raw frames, expected 32 x 198 features, raw logits and ONNX probabilities for 4 cases at varied video aspects; TypeScript features must match within 1e-5 and probabilities within 0.001.

## 7. Later stages (planned)

### J and Z

Both are movements, so add a small temporal recogniser over a short landmark sequence, starting by tracing the fingertip path. Keep the 24-letter model unchanged. Record J, Z and non-J/Z movement from several consenting people.

### Word signs

- The first implementation was a 20-word v1 model (supplied PyTorch artifact, TypeScript CNN + Transformer forward pass, manual top-3 candidates); it is frozen and no longer loaded.
- The current v2 implementation is **built**: a **Letters | Words** switch, **245 words** read from the supplied `words_config.json` at runtime, the supplied ONNX model run in a Web Worker with `onnxruntime-web@1.31.1` (self-hosted wasm), hands-free capture (hand appears → still or dropped → predict once), automatic top-word append, and underlined low-confidence words that reveal their other two top guesses for correction. Test non-sign motion and an unseen-signer baseline; idle/non-sign rejection is still not a dedicated class.
- Growing the vocabulary further or changing the model requires a newly approved model in a new version folder; do not edit existing version folders. A design reference is the 1D-CNN plus Transformer that [won Google’s 250-sign contest](https://cs231n.stanford.edu/2024/papers/live-non-isolated-sign-language-recognition-using-transformers.pdf).
- Word correction should eventually feed reviewed English templates; keep confidence review and correction available for any new model.

### Speech-to-sign

1. Browser speech recognition, or [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on your own server if tests require it. Typing always works.
2. The speaker edits the text.
3. Match reviewed phrases, then known signs, then fingerspelling. Say when something cannot be signed.
4. Until the avatar exists, show consented sign videos or letter images.

### Avatar

- Use [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) (MIT, repository archived, keep a copy), with [rocketbox-threejs](https://github.com/ch-bas/rocketbox-threejs) for glTF and three.js to play it.
- Record a fluent signer, extract landmarks, convert to bone rotations, add face expressions, and have the reviewer approve each clip.
- Motion conversion is the riskiest step. Fall back to the signer’s videos, with permission.

## 8. Delivery

### Deployment and dependencies

- Host static files on GitHub Pages or Cloudflare Pages; camera access needs HTTPS. For a GitHub project page, set Vite `base` to the repository name.
- Runtime: React, `@mediapipe/tasks-vision` pinned to exactly 0.10.14, and `onnxruntime-web` pinned to exactly 1.31.1 for the supplied word ONNX model. Development: TypeScript, Vite, Vitest. Commit the lockfile.
- Host the MediaPipe wasm/task files, the ONNX model and config, and the ORT wasm runtime with the site (`public/mediapipe/`, `public/models/`, `public/ort/`). The service worker precaches the app shell, both models, ORT wasm and MediaPipe files for offline production use.
- Offline tools: Python, scikit-learn 1.6.1 (letter fixtures), Python `onnxruntime`/NumPy (v2 word fixtures), PyTorch (legacy v1 only), Colab. No database or paid API.
- Keep raw video out of Git. Personal samples and test/teach storage were removed; do not collect them.

### Team

Recognition and data; website; testing and reviewer contact; speech and avatar. Review each other’s pull requests.

### Roadmap (assumes 16 weeks)

| Weeks | Work | Gate to pass |
| --- | --- | --- |
| 1–2 | **Done:** training and demo. **Left:** baseline tests, reviewer | Scores for two people, model only |
| 3–4 | TypeScript port, parity tests, React screen | Parity passes; matches the demo |
| 5 | Deploy, phone testing | Works on two phones at 15 fps or more |
| 6–7 | J and Z, idle rejection | J and Z tested on unseen people |
| 8–10 | Word signs v1 (20 words) superseded by v2 (245 words, supplied ONNX) | Top 3 at least 85% on unseen signers; confidence review/correction retained |
| 11–12 | Speech and text to phrase matching | Scripted two-way task completed |
| 13–14 | Avatar trial, then reviewed clips | Reviewer understands 5 signs |
| 15–16 | User testing, freeze, report | Task success measured |

The vocabulary may grow further only after the word gate passes. The avatar is late and risky; a second teammate can try five signs earlier if it does not delay sign-to-text.

### Testing

| Level | What to check |
| --- | --- |
| Unit | `normalise`, `predict`, decoder timing, 8-frame averaging; word features, capture state, config/aliases, sentence tokens, ranking, softmax |
| Parity | TypeScript against joblib letter fixtures at three aspect ratios and ONNX v2 word fixtures at varied aspects |
| Recognition | At least 3 people outside the training data; per-letter/word confusion; report people, trials and split |
| Robustness | Left and right hands, lighting, backgrounds, distance, idle hands/non-sign motion |
| Browser | Chrome, Edge, Android Chrome, iPhone Safari; permission denied, no camera, camera busy, portrait; worker/ONNX loading |
| Speed | Frames per second, time to accept a letter, word inference latency, first-load size |
| Later | Speech error rate; avatar signs named by the reviewer without captions |

### Risks

| Risk | Response |
| --- | --- |
| Model works for the team but not others | Test unseen people before adding features |
| Dataset has no documented signer split | Treat its scores as optimistic; rely on your own test |
| TypeScript differs from Python | Parity tests block the merge |
| Idle hands produce letters/words | Tune thresholds; low-confidence word review/correction; add a “not a sign” class only if tests show the need |
| Portrait phones differ from training aspect | Test both orientations; browser scaling uses live `videoWidth / videoHeight` |
| Slow phones | Measure with the Words debug panel (FPS, landmark time, model time); then throttle inference, lower resolution or use a worker/GPU delegate (worker already used) |
| Supplied word scores are mistaken for site accuracy | Label them as the artifact's held-out split figures; record a fresh baseline before claims |
| Worker/ORT assets fail offline or at a sub-path | Base-URL-resolved URLs, self-hosted wasm/manifest checks, service worker precache; test production offline |
| Dataset terms or missing words | Check before choosing the vocabulary |
| No fluent reviewer | State that correctness is unverified |

### OpenCode build tasks

Put these rules in `AGENTS.md`:

- Read `docs/system-design.md` first and do one task at a time.
- Do not change model weights, class order or preprocessing. Do not retrain, replace or re-export either model; supplied ONNX stays byte-for-byte.
- TypeScript strict mode. Add tests with each recognition change. Add no dependency without a stated reason.
- Never report an accuracy figure that was not measured.

| Task | Build | Done when |
| --- | --- | --- |
| T1 | Vite React TypeScript project, layout above, Vitest | Build and tests run on Windows |
| T2 | Copy artifacts; write manifest and fixtures | Shapes checked, fixtures created |
| T3 | `normalise.ts` and `mlp.ts` | Parity test passes |
| T4 | Camera and hand tracker hooks, skeleton overlay | Starts, stops and reports errors cleanly |
| T5 | Decoder and sign-to-text screen | Behaves like `ishara.html` |
| T6 | Test mode and Teach mode | Removed at user request; panels, modules, storage and tests deleted |
| T7 | Self-hosted MediaPipe files, deployment | Works over HTTPS on two phones (two-phone check deferred by owner) |
| Words v1 | 20-word supplied model, Holistic tracker, TypeScript forward pass, top-3 manual candidates | Superseded; frozen and no longer loaded; verified before replacement |
| Words v2 | 245-word supplied ONNX model, runtime config, Holistic tracker, hands-free capture, ORT Web Worker, sentence/correction UI, debug metrics | ONNX word parity fixtures pass; build and tests pass |

Start J and Z only after T7 and a recorded baseline.
