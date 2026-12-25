# Ishara: system design

## 1. Status, scope and priorities

Ishara is an **American Sign Language (ASL) and English assistant**. A letter recogniser works as a single web page. The React website, J and Z, word signs, speech-to-sign and the avatar are still to be built.

| Item | Status |
| --- | --- |
| Colab training notebook (`ishara_train_and_export.ipynb`) | **Done** |
| 24-letter classifier trained on the Hugging Face ASLNow data | **Done** |
| `ishara.html` demo with live camera and hand lines | **Done**; reported as working pretty good |
| `ishara_letters.json` and `ishara_letters.joblib` exports | **Done** |
| Recorded accuracy on people outside the training data | **Not done** |
| React + TypeScript + Vite website | Planned, next |
| J and Z, then word signs | Planned |
| Speech-to-sign, then avatar | Planned |

Priority order: sign-to-text letters on the website, J and Z, vocabulary, speech-to-sign, avatar.

### Vision and scope

A Deaf person and a hearing person should be able to finish a short task and both know they were understood. The target setting is a help desk. ASL has its own word order and facial grammar, so Ishara does not claim general translation.

Deaf people in Bangladesh mainly use Bangla Sign Language. Present this version as a technical demonstration in ASL.

- **Must have:** letters, a small word vocabulary with confirmation, English speech or text input, avatar playback of reviewed signs, fingerspelling.
- **Should have:** offline use, a practice mode.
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

Ishara is a static web app. Camera processing and classification run on the device. In the diagram, the left letter pipeline exists in the demo page; word confirmation and the whole right side are planned.

```mermaid
flowchart TB
  subgraph S2T["Sign to text"]
    A["Phone or webcam camera"] --> B["MediaPipe HandLandmarker"] --> C["63 features"] --> D["MLP letter classifier: built"] --> E["Smoothing and hold to accept: built"]
  end
  subgraph S2S["Speech to sign: planned"]
    F["Microphone or keyboard"] --> G["Speech to text"] --> H["Edit, then match phrases"] --> I["Avatar player"]
  end
  E --> J["Conversation screen: planned"]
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
| Offline | Sign-to-text works after first load (planned) |
| Avatar | At least 30 fps; clips approved by the ASL reviewer |

### Target conversation (planned)

1. The hearing person speaks or types, fixes the transcript and presses Show. The avatar signs it with English captions.
2. The signer fingerspells or signs. Letters build words; word signs show three candidates to confirm.
3. The signer presses Done and the text is shown large.

## 4. Recognition pipeline as built

`camera → HandLandmarker → 63 features → MLP → smoothing → text`

The first design proposed Holistic landmarks, a PyTorch model and ONNX. The working letter system uses **MediaPipe HandLandmarker, a scikit-learn multilayer perceptron (MLP) and plain JavaScript maths**. ONNX is not used.

### Camera and landmarks

- `getUserMedia`, ideally 640×480, front camera. The preview is mirrored; the model reads unmirrored coordinates.
- `@mediapipe/tasks-vision` 0.10.14, HandLandmarker `float16/1`, video mode, one hand. It returns 21 points (x, y, z).
- The demo loads the library and model from the internet and draws the points and connections on a canvas.

### Preprocessing

This must be identical in training and in the browser.

1. Multiply x and z by the aspect ratio (width ÷ height). Training assumes 4:3 because the dataset does not record it; the browser uses the real video size.
2. Subtract the wrist (point 0) from every point.
3. Divide by the largest wrist-to-point distance.
4. Flatten in point order as x, y, z: 63 numbers.

### Model

| Property | Value |
| --- | --- |
| Layers | 63 → 256 (ReLU) → 128 (ReLU) → 24 (softmax) |
| Parameters | 52,376 |
| Classes | A–Y without J |
| Split | 85/15, stratified by letter, random (same people on both sides) |
| Augmentation | Mirroring, 3D rotations (±0.25–0.3 rad), horizontal stretch 0.85–1.15, jitter 0.015 |
| Training | alpha 0.0001, batch 256, 50 iterations, no early stopping, seed 0 |

**Evaluation so far:** no score for this model has been recorded. The 96% seen earlier came from a smaller, first model on a random split, so do not report it for this one.

### From frames to text (as in the demo)

- Average the probabilities of the last 8 frames.
- Accept a letter at 0.7 confidence or more, held for 0.9 s. A repeat needs a change of hand shape.
- No hand for 1.2 s adds a space. Delete, Space and Clear are buttons.
- **Test mode:** 24 letters in random order, 4 s each, majority of the last second.
- **Teach my hand:** 40 samples per letter in `localStorage`. If the nearest sample is within 0.45, the output becomes 0.4 × model plus 0.6 on that letter. This personalises; it does not retrain.

### Known limitations

- Always chooses one of 24 letters when a hand is visible; only the threshold filters it.
- No J or Z, one hand only, no words.
- The 8-frame window lasts longer on slow phones.
- M, N, S, T, A and E are likely confusions (not yet measured).

## 5. Model artifacts

| Artifact | Contents | Production role |
| --- | --- | --- |
| `ishara_letters.json` | `classes` (letters), `weights` (3 matrices, input × output), `biases`; 5 decimals | **Loaded by the website** |
| `ishara_letters.joblib` | scikit-learn model; its classes are numbers 0–23 that index the letter list | Offline reference for tests only |
| `ishara_train_and_export.ipynb` | Data loading, training, page export | Source of truth for preprocessing and training |
| `ishara.html` | Demo with the weights embedded | Behaviour reference during the port |

Check once that the JSON shapes are 63×256, 256×128 and 128×24, so the files come from the current notebook. Record the scikit-learn version used; joblib files are not safe across versions, and never load one from an untrusted source.

**Do not retrain or replace this model** unless a recorded test shows a need, such as unseen-signer results below target or a repeated confusion that thresholds cannot fix. A new model gets a new version folder.

## 6. React + TypeScript + Vite integration

Port the maths to TypeScript and load the JSON as a static file.

| Option | Verdict |
| --- | --- |
| TypeScript forward pass | **Choose.** The same maths already runs in the demo; no conversion or extra runtime |
| ONNX Runtime Web | Not now. Needs conversion and a runtime for a very small model |
| TensorFlow.js | Rejected. Conversion with no benefit |
| Python server using joblib | Rejected. Adds hosting and delay, and sends data off the device |
| Embed `ishara.html` in a frame | Rejected. Hard to test or extend |

### Project layout

```text
ishara/
  AGENTS.md
  docs/system-design.md
  ml/                    notebook, joblib, make_fixtures.py
  legacy/ishara.html
  public/models/letters/v1/{model.json, manifest.json}
  public/mediapipe/      wasm files, hand_landmarker.task
  src/
    recognition/         normalise.ts, mlp.ts, personal.ts, decoder.ts, types.ts
    camera/              useCamera.ts, useHandTracker.ts, drawHand.ts
    features/sign-to-text/
    features/test-mode/
  tests/                 fixtures.json, parity.test.ts
```

### Module contracts

```ts
type Landmark = { x: number; y: number; z: number };
type LetterModel = { classes: string[]; weights: number[][][]; biases: number[][] };

normalise(points: Landmark[], aspect: number): Float32Array | null;
predict(model: LetterModel, features: Float32Array): number[];
step(state: DecoderState, probs: number[] | null, nowMs: number):
  { state: DecoderState; accepted?: string; confidence: number };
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

Tests pass when class order matches and every TypeScript probability is within 0.001.

## 7. Later stages (planned)

### J and Z

Both are movements, so add a small temporal recogniser over a short landmark sequence, starting by tracing the fingertip path. Keep the 24-letter model unchanged. Record J, Z and non-J/Z movement from several consenting people.

### Word signs

- A second model with a **Letters / Words** switch. Start with about 20 help-desk words that a public dataset contains, then 30, then 60–100.
- Candidate: 1D-CNN plus Transformer over hand, pose and face points, a design that [won Google’s 250-sign contest](https://cs231n.stanford.edu/2024/papers/live-non-isolated-sign-language-recognition-using-transformers.pdf).
- This needs Holistic or pose tracking. Decide the browser runtime then; ONNX Runtime Web is a likely choice for this larger model.
- Show three candidates, reject non-signs, and turn confirmed words into reviewed English templates.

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
- Runtime: React, `@mediapipe/tasks-vision` pinned to 0.10.14. Development: TypeScript, Vite, Vitest. Commit the lockfile.
- Host the MediaPipe wasm and model files with the site. Add a service worker for offline use after integration works.
- Offline tools: Python, scikit-learn, NumPy, joblib, Colab. No database or paid API.
- Keep raw video out of Git. Teach-my-hand data stays in the user’s browser.

### Team

Recognition and data; website; testing and reviewer contact; speech and avatar. Review each other’s pull requests.

### Roadmap (assumes 16 weeks)

| Weeks | Work | Gate to pass |
| --- | --- | --- |
| 1–2 | **Done:** training and demo. **Left:** baseline tests, reviewer | Scores for two people, model only |
| 3–4 | TypeScript port, parity tests, React screen | Parity passes; matches the demo |
| 5 | Deploy, phone testing, test mode | Works on two phones at 15 fps or more |
| 6–7 | J and Z, idle rejection | J and Z tested on unseen people |
| 8–10 | 20, then 30 word signs | Top 3 at least 85% on unseen signers |
| 11–12 | Speech and text to phrase matching | Scripted two-way task completed |
| 13–14 | Avatar trial, then reviewed clips | Reviewer understands 5 signs |
| 15–16 | User testing, freeze, report | Task success measured |

The vocabulary may grow to 60–100 signs only after the word gate passes. The avatar is late and risky; a second teammate can try five signs earlier if it does not delay sign-to-text.

### Testing

| Level | What to check |
| --- | --- |
| Unit | `normalise`, `predict`, decoder timing, personal-sample blend |
| Parity | TypeScript against joblib fixtures at three aspect ratios |
| Recognition | At least 3 people outside the training data, model only; per-letter confusion; report people and trials |
| Robustness | Left and right hands, lighting, backgrounds, distance, idle hands |
| Browser | Chrome, Edge, Android Chrome, iPhone Safari; permission denied, no camera, camera busy, portrait |
| Speed | Frames per second, time to accept a letter, first-load size |
| Later | Speech error rate; avatar signs named by the reviewer without captions |

### Risks

| Risk | Response |
| --- | --- |
| Model works for the team but not others | Test unseen people before adding features |
| Dataset has no documented signer split | Treat its scores as optimistic; rely on your own test |
| TypeScript differs from Python | Parity tests block the merge |
| Idle hands produce letters | Tune thresholds; add a “not a letter” class only if tests show the need |
| Portrait phones differ from the 4:3 assumption | Test both orientations |
| Slow phones | Measure first; then lower resolution or use a worker or GPU delegate |
| Personal samples inflate scores | Test with them off and label results |
| Dataset terms or missing words | Check before choosing the vocabulary |
| No fluent reviewer | State that correctness is unverified |

### OpenCode build tasks

Put these rules in `AGENTS.md`:

- Read `docs/system-design.md` first and do one task at a time.
- Do not change model weights, class order or preprocessing. Do not retrain or convert the model.
- TypeScript strict mode. Add tests with each recognition change. Add no dependency without a stated reason.
- Never report an accuracy figure that was not measured.

| Task | Build | Done when |
| --- | --- | --- |
| T1 | Vite React TypeScript project, layout above, Vitest | Build and tests run on Windows |
| T2 | Copy artifacts; write manifest and fixtures | Shapes checked, fixtures created |
| T3 | `normalise.ts` and `mlp.ts` | Parity test passes |
| T4 | Camera and hand tracker hooks, skeleton overlay | Starts, stops and reports errors cleanly |
| T5 | Decoder and sign-to-text screen | Behaves like `ishara.html` |
| T6 | Test mode (personal samples off by default) and Teach mode | Score and mistakes can be saved |
| T7 | Self-hosted MediaPipe files, deployment | Works over HTTPS on two phones |

Start J and Z only after T7 and a recorded baseline.
