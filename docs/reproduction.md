# Reproduce the benchmark

## Read the evidence without the data

Run from the repository root with Python 3.12 or newer.

```bash
python scripts/verify.py
python scripts/dashboard.py --check
```

These checks use the standard library. The first reconciles aggregates. The second ensures the offline page contains the current snapshot. Download reports/dashboard.html and open it directly in a browser. GitHub's file viewer shows the source.

## Set up the experiment

Use a fresh checkout and virtual environment. On Windows activate with `.venv/Scripts/Activate.ps1`. The commands below show a POSIX shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check fraudlab tests scripts
```

The [executed notebook](../notebooks/01_review_capacity.ipynb) uses reports/profile.json and reports/results.json. It can run from the root or the notebooks folder with the Python environment above. Choose that kernel in your notebook editor.

The local reference run used Windows, Python 3.14.7, NumPy 2.5.5, pandas 3.1.2, PyArrow 26.0.1, SciPy 1.18.1, scikit-learn 1.10.0, LightGBM 4.7.0 and XGBoost 3.4.1. See [the recorded environment](../constraints-reference.txt) for exact direct pins. The default install allows compatible versions. Different library builds, threading and numerical precision can shift cases near the cutoff.

## Rebuild locally

Obtain the original file under the [dataset terms](../DATA.md). Keep a private local working directory. Never load joblib artifacts supplied by an untrusted source. Training writes its own files in artifacts/. Start a fresh working directory for a new run.

```bash
python -m fraudlab.prepare data/Base.csv
python scripts/profile_data.py
python -m fraudlab.train
python -m fraudlab.audit
python scripts/export.py
python scripts/verify.py artifacts/replay.json
```

The training entry point fits expanding windows and writes local development predictions. Only months 0–5 are requested for training and selection. Input preparation converts all rows. Audit reads months 6–7 after freezing. A validation replay can take substantial CPU time.

| Step | Evidence |
|---|---|
| Profile | artifacts/profile.json contains counts and missing codes |
| Earlier ensemble | artifacts/validation/development.json scores 22 alternatives |
| Correction | artifacts/results/development.json scores 72 bounded rules |
| Freeze | artifacts/selection/policy.json records the rule and hashes of code, development metrics and model files |
| Audit | artifacts/results/audit.json records subgroup comparisons, drift and paired uncertainty |
| Public comparison | artifacts/replay.json uses the same subset of aggregates as reports/results.json |

The earlier comparison uses the historical mixed_3 ensemble, fixed in source so that the comparator cannot silently switch across environments. The re-estimated selection is logged separately. The correction grid is selected again on development predictions. If no rule qualifies, training stops. Do not select a replacement using the evaluation data. File hashes detect accidental changes within the working directory. They are not an independent time stamp or a security guarantee.

To score a complete future batch after training, use `python -m fraudlab.score data/closed_months.parquet artifacts/queue.csv`. Supply month 6 or later plus all original application fields and exclude fraud_bool. Use the same numeric types and sentinel conventions. Do not split one month into independent files. The output preserves input positions and refuses to overwrite an existing CSV.

## Docker Compose

```bash
docker compose up --build dashboard
```

Open [the dashboard](http://localhost:8080) and stop it with `docker compose down`. The serving image contains only the standalone analysis page. The optional research service mounts data/ and artifacts/ from the host and runs with networking disabled. Create both directories first and place Base.csv under data/.

```bash
docker compose --profile research build research
docker compose run --rm research
docker compose run --rm research python -m fraudlab.prepare data/Base.csv
docker compose run --rm research python -m fraudlab.train
docker compose run --rm research python -m fraudlab.audit
```

The default research command checks the published numbers. Container builds require network access for dependencies. The GitHub workflow runs source checks and builds both images, checks the served bytes and uploads the HTML artifact. It does not publish an image, deploy a service or download the dataset. The initial local release environment lacked Docker. Inspect the first hosted check before relying on container support.
