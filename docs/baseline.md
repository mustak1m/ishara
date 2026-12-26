# Model-only baseline protocol

The project rule is: **do not start J/Z, speech-to-sign or the avatar until
T7 is complete and a baseline has been recorded on people outside the training
data** (`AGENTS.md`, `docs/system-design.md`). The 20-word v1 model, the
245-word v2 model and the removal of test/teach were requested separately and
do not replace a baseline.

No baseline has been recorded yet. Nothing in this repository may claim an
accuracy figure until real model-only reports exist.

> **Current build note:** the in-site **Check accuracy (test mode)** and
> **Teach my hand** panels were removed at the user's request, along with
> personal-sample storage. The UI steps below describe that retired feature and
> cannot be run in the current app. Keep this protocol for a future standalone
> evaluation harness; any replacement must still record who was tested, runs,
> trials and split.

## What to measure

- The frozen v1 model, **24 static letters**, one hand, in the browser.
- **Model only:** test mode with the “Use my taught samples in this test”
  checkbox **off** (it is off by default). Do not use Teach my hand for these
  runs; use a clean browser profile or press **Forget my samples** first so no
  taught samples exist. Every saved report must say
  `"personalSamplesUsed": false`.
- At least **3 consenting people outside the training data** (the design’s
  testing table asks for at least 3 people; the roadmap gate names 2 — use 3
  where possible). Record the actual number of people and runs.
- One run is all 24 letters once in random order, 4 s each, majority of the
  final second. Aim for at least one full run per person; a second run is
  useful to see variation. Report the actual run and letter-trial counts.

Consent and privacy:

- Explain that only scores and the letter-level mistakes are saved as a JSON
  file; no video, images, landmarks or personal samples are stored or uploaded.
- Use anonymous participant codes (`P1`, `P2`, …), never names, in file or
  folder names.
- Do not commit raw video or camera captures. The saved score reports contain
  no personal sample data.

## Steps per participant

1. Open the deployed HTTPS site (or `localhost` during development) in Chrome,
   Edge or Safari with a working camera.
2. Confirm there are no personal samples (`No personal samples.`) or press
   **Forget my samples** if the browser has any.
3. Press **Start camera** and wait for the preview and skeleton.
4. Leave **“Use my taught samples in this test (off by default)”** unticked.
5. Press **Test me on all 24 letters**, show each prompted letter, and wait for
   the result.
6. Press **Save result (.json)**. Confirm the result line ends with
   `(model only)`.
7. Put the downloaded file at:

   ```text
   baseline-reports/<participant-code>/<run>.json
   ```

Repeat for each run and participant.

## Summarise the saved reports

```powershell
npm run baseline:summary -- baseline-reports
```

The script rejects malformed reports and any report with
`personalSamplesUsed: true` so taught-sample runs cannot mix into the model-only
baseline. It prints people, runs, letter trials, overall and per-person
accuracy, and per-letter confusion counts.

When reporting the result, always state:

- who was tested (number of people, not frames) and that they are outside the
  training data,
- the number of runs and letter trials,
- that test mode was used and personal samples were off,
- that correctness has not been verified by an ASL-fluent reviewer and the
  dataset has no documented signer split,
- that the figure is only a baseline for these people and runs, not a general
  accuracy claim.

If the baseline is below the design target (top-1 at least 75% on unseen
signers), record the confusion table and decide whether thresholds or a new
model version are needed. Do not edit existing model version files.
