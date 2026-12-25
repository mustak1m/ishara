# ml — preserved model sources

Treat everything here as **read-only** except when deliberately regenerating
`tests/fixtures.json` with the script below.

| File | What it is |
| --- | --- |
| `ishara_train_and_export.ipynb` | Original Colab notebook, unchanged. Fetches ASLNow, trains the MLP, exports `ishara.html`. No saved outputs, so it records no accuracy. Exports only the HTML (the JSON and joblib were dumped separately from the same trained model). |
| `ishara_letters.joblib` | The trained scikit-learn `MLPClassifier`, unchanged. Written by **scikit-learn 1.6.1**. Full float32 precision; the website loads `public/models/letters/v1/model.json` instead. Never load a joblib from an untrusted source. |
| `make_fixtures.py` | Runs Python `normalise` + `joblib.predict_proba` on 30 seeded random hands (10 each at aspect 4:3, 16:9 and 3:4) and writes `tests/fixtures.json`. Does not retrain or modify anything. |

## Regenerating `tests/fixtures.json`

The joblib was written by scikit-learn 1.6.1, which has no Python 3.14 wheel.
Use Python 3.12 or 3.13 (or Colab) in a throwaway virtual environment:

```powershell
# From the repository root, with Python 3.13 available
py -3.13 -m venv .venv-fixtures
.\.venv-fixtures\Scripts\python -m pip install scikit-learn==1.6.1 numpy==2.5.5 joblib==1.6.0
.\.venv-fixtures\Scripts\python .\ml\make_fixtures.py
```

The committed fixtures were generated with Python 3.13.18, scikit-learn 1.6.1,
NumPy 2.5.5 and joblib 1.6.0. The script refuses to run under another
scikit-learn version unless `--allow-version-mismatch` is passed, which records
the actual version in the fixture metadata and manifest instead.

After regenerating, update `sha256`, `sizeBytes` and `generatedWith` for the
fixtures in `public/models/letters/v1/manifest.json` if they changed. Never
hand-edit `tests/fixtures.json` or the model files.

## Checking the model against the joblib (done once, for provenance)

Loading the joblib with scikit-learn 1.6.1 shows `classes_ = 0..23` indexing
`ABCDEFGHIKLMNOPQRSTUVWXY`, `coefs_` shapes `(63, 256)`, `256×128`, `128×24`,
`intercepts_` shapes `(256,)`, `(128,)`, `(24,)`, and the notebook
hyperparameters: `hidden_layer_sizes=(256, 128)`, `alpha=0.0001`,
`batch_size=256`, `max_iter=50`, `n_iter_=50`, `early_stopping=False`,
`random_state=0`. `model.json` equals `np.round(parameters, 5)` stored as
float32; it differs from the joblib by at most 5.01e-6.
