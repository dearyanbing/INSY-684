# Telco Customer Churn: an end-to-end MLOps system

INSY 684 group project, McGill MMA (Fall 2026).

Team: Alex Zhao, Yanbing Zhao, Asma Sardar, Fatima Ali, Cara Yu, Liz Li, Esteban Shen

**Contents:** [Problem](#problem) · [Architecture](#architecture) · [Run it locally](#run-it-locally) ·
[Tools](#tools-and-what-each-one-does) · [Monitoring and drift](#monitoring-normal-traffic-vs-drift) ·
[Tests and CI/CD](#tests-and-cicd) · [Repository layout](#repository-layout) · [How we work](#how-we-work)

## Problem

A telecom company loses revenue every time a customer cancels. The retention team can afford to send discount offers to only
some of the customers, so they need to know **which customers are most likely to leave**. We predict that probability for each
customer and recommend an offer when it is at least **0.45** (a threshold chosen to catch most churners without flooding the
team with offers).

* **Data:** IBM Telco Customer Churn, 7,043 customers, 19 input columns (contract, tenure, charges, services, ...), about 26.5 % churn.
  It continues our INSY 674 project; the focus here is the MLOps system around the model, not the model itself.
* **Model:** three candidates (logistic regression, random forest, histogram gradient boosting) compared by 5-fold cross-validated
  PR-AUC on the training split; the winner is registered in MLflow as `telco-churn-classifier@champion`.
* **What the system does:** train and register the model as an orchestrated flow, serve it behind an API and a web form, log every
  prediction, and watch the live service for errors, slowdowns and drift, with an alert and a retraining path when the data changes.

## Architecture

Diagram as code (Mermaid); GitHub renders it. Solid arrows are calls or data flows at run time; the dotted arrow is the
retraining path that starts when drift is confirmed.

```mermaid
flowchart LR
    subgraph Training["Training (Prefect flow)"]
        D[IBM Telco CSV<br/>scripts/download_data.py] --> V[validate data<br/>churn.validation]
        V --> T[train + 5-fold CV<br/>LR, RF, HistGB]
    end

    subgraph Registry["MLflow (container)"]
        T -->|params, metrics, models| X[experiment tracking<br/>telco-churn]
        X -->|best CV PR-AUC| R[model registry<br/>telco-churn-classifier @champion]
    end

    subgraph Serving
        U((User)) --> FE[Frontend<br/>Streamlit form, :8501]
        FE -->|POST /predict| API[Model API<br/>FastAPI, :8000]
        SIM[Traffic simulator<br/>normal or drifted customers] -->|POST /predict, /feedback| API
        R -->|loads @champion| API
    end

    subgraph Monitoring
        API -->|one row per prediction| PG[(PostgreSQL<br/>predictions table)]
        PG --> MON[Monitor service, every 60 s<br/>Evidently drift + performance<br/>on the last 10 min]
        MON -->|one row per check| DM[(PostgreSQL<br/>drift_metrics table)]
        API -->|GET /metrics| PR[Prometheus<br/>scrapes every 15 s + alert rules]
        MON -->|GET /metrics :8001| PR
        PR --> GF[Grafana dashboard<br/>provisioned from the repo]
    end

    MON -.->|drift share at or above 0.30<br/>max once per 30 min| RT[retrain_on_drift flow]
    RT -.-> T

    subgraph GitHub
        BR[feature branch] -->|pull request + review| CI[CI: unit tests<br/>+ compose integration test]
        CI -->|merge to main| CD[CD: build image<br/>push to GHCR]
    end
```

**A user's request, step by step:** the user fills in the Streamlit form → the frontend container sends `POST /predict` to the API
container → the API scores the customer with the `@champion` model it loaded from the MLflow registry → it returns the churn
probability and the offer decision to the frontend, logs the inputs and score to PostgreSQL, and updates its Prometheus counters,
which Grafana shows within 15 seconds.

## Run it locally

Needs Docker Desktop (or Docker Engine with the compose plugin) and Python 3.11 for training and the simulator.

### 1. Start the stack

```bash
git clone https://github.com/dearyanbing/INSY-684.git && cd INSY-684
docker compose up -d --build --wait
```

| Service | URL | What it is |
|---|---|---|
| Frontend | http://localhost:8501 | web form for one customer |
| Model API | http://localhost:8000/docs | FastAPI, interactive docs |
| MLflow | http://localhost:5001 | experiments and model registry (5001 because macOS AirPlay uses 5000) |
| Prometheus | http://localhost:9090 | metrics and alert rules (`/alerts`) |
| Grafana | http://localhost:3000 | dashboard **Telco churn - prediction API** (login admin/admin, or view anonymously) |
| Monitor | http://localhost:8001/metrics | drift and model-performance check every 60 s, Prometheus metrics |
| PostgreSQL | localhost:5433 | prediction log and drift checks (user, password and database: `churn`) |

### 2. Train and register the model (Prefect flow)

The API serves whatever model has the `@champion` alias, so train once after the first start:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

MLFLOW_TRACKING_URI=http://localhost:5001 python flows/training_flow.py
```

The flow downloads the data, validates it, cross-validates the three candidates, logs each one as an MLflow run and registers the
best one as `telco-churn-classifier@champion`. The API loads the model on its next request; `GET /health` shows the version in use.

### 3. Send traffic (simulator)

```bash
docker compose --profile simulate run --rm simulator                                    # in compose: 200 normal, then 200 new_customers
python simulator/simulate.py --n 1440 --rate 2                                          # or from the host: 12 min of normal customers
python simulator/simulate.py --n 2000 --rate 2 --drift new_customers --drift-after 0    # drifted customers
```

The simulator also reports each customer's real outcome to `POST /feedback` (turn this off with `--no-feedback`), so the
monitor can measure model accuracy, precision, recall and F1 on live predictions, not only input drift.

Drift scenarios (`simulator/drift.py`): `price_hike` (monthly charges up about 30 %), `new_customers` (tenure 0 to 5
months, all month-to-month) and `fiber_shift` (80 % of customers move to fiber optic). `--drift-after N` sends N normal requests first.

### 4. Drift checks and retraining

The `monitor` service does this on its own: every 60 s it checks the predictions from the last 10 minutes with Evidently,
saves the result to the `drift_metrics` table, and starts the `retrain_on_drift` Prefect flow when the drift share reaches 0.30
(at most once every 30 minutes). The new model is registered as `@champion`; restart the API to serve it
(`docker compose restart api`). To run the same steps by hand:

```bash
DATABASE_URL=postgresql://churn:churn@localhost:5433/churn python -m churn.drift_report --since 2026-12-04 --save
python -c "from flows.training_flow import retrain_on_drift; retrain_on_drift(drift_share=0.42)"   # share from the report
```

### 5. Stop

```bash
docker compose down        # stop everything, keep MLflow runs and the prediction log
docker compose down -v     # also delete the volumes (MLflow data, PostgreSQL data)
```

## Tools and what each one does

| Tool | Where | Role in this project |
|---|---|---|
| **Docker Compose** | `docker-compose.yml` | Starts and stops the whole stack with one command: MLflow, PostgreSQL, API, frontend, monitor, Prometheus, Grafana (plus the simulator under the `simulate` profile). |
| **MLflow** | `mlflow` service, `src/churn/train.py` | Tracks every training run (model parameters, CV PR-AUC, test PR-AUC, ROC-AUC, precision, recall, F1) and keeps the **model registry**; the best run is registered and gets the `champion` alias, which the API loads. |
| **Prefect** | `flows/training_flow.py` | Runs training as a flow, not a notebook: `get_data` (with retries) → `load_and_clean` → `validate_data` → `train_and_register`. A second flow, `retrain_on_drift`, retrains only when the drift share reaches 0.30; the monitor service calls it. |
| **FastAPI** (model API) | `src/churn/api.py`, `docker/api.Dockerfile` | Own container. `POST /predict` and `/predict/batch` return the churn probability and offer decision; inputs are validated (bad input → 422, no model → 503 with the reason); `POST /feedback` records whether a scored customer really churned; `GET /health`; `GET /metrics` for Prometheus. |
| **Streamlit** (frontend) | `frontend/` | Own container. A form with the customer's 19 fields that calls the API and shows the probability and a plain-language recommendation; API errors are shown to the user instead of crashing. |
| **Traffic simulator** | `simulator/` | Python script that sends unseen customers (sampled from the data) to the API at a set rate, with an option to inject one of three drift scenarios after a set number of requests, and sends the real outcome to `/feedback`. Runs from the host or as the compose `simulator` service. |
| **PostgreSQL** | `postgres` service, `monitoring/schema.sql`, `src/churn/prediction_log.py` | Stores one row per prediction: the inputs, the score, the decision, the model version and time, plus `actual_churn`, filled in through `/feedback`. A second table, `drift_metrics`, keeps one row per monitor check. If the database is down, the API still answers. |
| **Evidently** | `src/churn/drift_report.py` | Compares the logged inputs with the training data (`DataDriftPreset`), saves an HTML report and returns the share of drifted columns; drift is confirmed when at least 30 % of the 19 columns drift. `run_performance` scores the labeled predictions. |
| **Monitor service** | `src/churn/monitor.py`, `docker/monitor.Dockerfile` | Own container. Runs the Evidently drift and performance checks every 60 s, saves them to `drift_metrics`, exposes `churn_drift_share`, `churn_drift_detected`, `churn_model_performance` and `churn_retrains_total` on port 8001, and starts retraining when drift is confirmed. |
| **Prometheus** | `monitoring/prometheus.yml`, `monitoring/alert_rules.yml` | Scrapes the API's `/metrics` (predictions by decision, score histogram, latency histogram, requests and errors, model loaded) and the monitor's `/metrics` every 15 s, and evaluates the alert rules. |
| **Grafana** | `monitoring/grafana/` | Dashboard and data source are **provisioned from the repo**, so they appear on first start: API and model status, predictions per minute, offer rate, average score, score distribution, p95 latency. |
| **GitHub Actions** | `.github/workflows/` | **CI** (`ci.yml`) runs the unit tests on every push and pull request, and the compose integration test on pull requests and `main`. **CD** (`cd.yml`) runs after CI passes on `main` and pushes the MLflow image to GitHub Container Registry (the API image step is written but still commented out in `cd.yml`). |
| **pytest** | `tests/` | Unit tests for data, validation, features, models, API, metrics, prediction log and drift; one integration test against the running stack. |

Why both kinds of monitoring: Evidently answers *has the data changed?* in batch, from the logged predictions; Prometheus and
Grafana answer *what is the live service doing right now?*

## Monitoring: normal traffic vs drift

The screenshots below come from one run of the stack on a laptop: the model was trained with the Prefect flow, then the simulator
sent 12 minutes of normal customers, then 17 minutes of the `new_customers` drift scenario.

**Normal traffic.** 1,440 customers sampled from the data, 2 requests per second (10:38 to 10:50). The offer rate settles at **24.3 %**, close to the 26.5 % churn rate in the data; the average churn score stays near 0.26, under the 0.45 threshold; p95 latency is 84 ms. Evidently on these logged predictions: **0 of 19 columns drift**.

![Grafana dashboard under normal traffic](docs/screenshots/dashboard-normal.png)

**After drift is injected.** From 10:51 the simulator sends 2,040 customers from the `new_customers` scenario (tenure 0 to 5 months, all month-to-month). The dashboard changes within a minute: the offer rate climbs to **55.5 %** and the panel changes colour, the average churn score crosses the 0.45 threshold, and the score distribution moves to the right. Latency does not change (79 ms), so the service is healthy and the change is in the data. Evidently on the 2,040 drifted predictions flags **`tenure`, `Contract` and `TotalCharges`** (3 of 19 columns, drift share 0.158).

![Grafana dashboard after drift is injected](docs/screenshots/dashboard-drift.png)

*These screenshots were taken before the monitor service was added and while the offer-rate alert was still set at 60 %.*

**Alert rules** (`monitoring/alert_rules.yml`, visible in Prometheus under *Alerts* and in Grafana under *Alerting*):

| Alert | Fires when | Response |
|---|---|---|
| `ChurnApiDown` | the API cannot be scraped for 1 minute | check the `api` container |
| `ChurnModelNotLoaded` | the API is up but has had no model for 2 minutes, so `/predict` returns 503 | run the training flow |
| `ChurnOfferRateHigh` | more than 40 % of scored customers get an offer over 10 minutes, for 5 minutes (normal traffic gets about 25 % with the hist_gradient_boosting champion; re-check if the champion changes, as logistic regression already offers about 45 %) | early drift signal: check the drift panels and the Evidently result |
| `ChurnApiErrorRateHigh` | more than 5 % of API requests fail (4xx or 5xx) over 5 minutes, for 2 minutes | see `churn_api_errors_total` by endpoint and status |
| `ChurnDataDrift` | the monitor's last Evidently check found drift (share of drifted columns at or above 0.30), for 1 minute | retraining starts automatically (`churn_retrains_total`); restart the API to serve the new `@champion` |
| `ChurnPredictionSlow` | p95 prediction time above 0.5 s for 5 minutes | check load and the API container |

**From alert to retraining.** The live signal is the offer rate in Prometheus (`ChurnOfferRateHigh`). The confirmation is the monitor's Evidently check on the logged predictions (`ChurnDataDrift`). The action is the `retrain_on_drift` Prefect flow, which the monitor starts and which re-registers `@champion` when the drift share is at least 0.30. In the run above, at the old 60 % setting, the offer-rate alert did not fire: the offer rate peaked at 55.5 % over 10 minutes. With the current 40 % line it would. The drift share was 0.158, below the 0.30 retraining threshold, so the flow logged `Skipping retraining: drift share 0.158 is below threshold 0.300`.

### Model and registry

| Run (CV PR-AUC, 5 folds) | Test PR-AUC | Test ROC-AUC | Test recall | Test precision |
|---|---|---|---|---|
| logistic_regression (0.660 ± 0.020) | 0.633 | 0.842 | 0.837 | 0.482 |
| random_forest (0.659 ± 0.019) | 0.647 | 0.840 | 0.824 | 0.499 |
| **hist_gradient_boosting (0.662 ± 0.019)**, registered as `@champion` | 0.654 | 0.839 | 0.578 | 0.598 |

Numbers from the training run above (test = 1,409 held-out customers, decision threshold 0.45). Model selection uses only the CV
score, so the test set is not used to pick the model.

![MLflow model registry with the champion alias](docs/screenshots/mlflow-registry.png)

![Streamlit frontend](docs/screenshots/frontend.png)

## Tests and CI/CD

```bash
pytest                                             # unit tests (no Docker needed)
docker compose up -d --build --wait
python scripts/download_data.py
MLFLOW_URL=http://localhost:5001 pytest -m integration -v   # training -> MLflow server -> registry -> load and score
```

| Area | Tests (`tests/`) |
|---|---|
| Data validation | required columns present, target is binary, unexpected values rejected, empty data fails (`test_data.py`, `test_validation.py`) |
| Preprocessing | blank `TotalCharges` become 0, no missing values after preprocessing, unseen categories handled (`test_data.py`, `test_models.py`) |
| Model | every candidate trains and predicts, CV runs on training data only, threshold boundary cases (`test_models.py`) |
| Sensible predictions | high-risk customer gets an offer, low-risk customer does not, bad input → 422, no model → 503 (`test_api.py`) |
| Drift and retraining | similar data → no drift, price hike flags `MonthlyCharges`, new-customer wave detected, retraining triggers at the threshold (`test_drift_report.py`, `test_validation.py`) |
| Monitoring | prediction log rows and `/feedback` labels, request and error counters, monitor loop (drift → retrain, cooldown, failures) (`test_prediction_log.py`, `test_metrics.py`, `test_api.py`, `test_monitor.py`) |
| Integration | trains against the MLflow server in compose, checks the `@champion` alias, loads it and scores the test set (ROC-AUC > 0.80) |

**CI** (`.github/workflows/ci.yml`) runs on every push and pull request; `main` is protected, so a pull request needs passing CI
and one approval before it can merge. **CD** (`.github/workflows/cd.yml`) starts when CI passes on `main`, builds exactly the commit CI tested and pushes the image,
tagged `latest` and with the commit SHA, to `ghcr.io/dearyanbing/insy-684/mlflow`. The API image step is already written in
`cd.yml` and is enabled by uncommenting it.

## Repository layout

```
docker-compose.yml          the full local stack
docker/                     Dockerfiles for MLflow, the API and the monitor
flows/training_flow.py      Prefect flows: training, retrain_on_drift
src/churn/
    config.py               paths, column lists, threshold, MLflow names
    data.py                 load, clean and split the data
    validation.py           data checks and the retraining rule
    features.py             preprocessing pipeline
    models.py               candidate models, CV and evaluation metrics
    train.py                trains, logs to MLflow, registers the best model
    api.py                  FastAPI prediction service
    metrics.py              Prometheus metrics
    prediction_log.py       PostgreSQL prediction log
    drift_report.py         Evidently drift and performance checks, drift_metrics table
    monitor.py              monitoring loop: checks, Prometheus gauges, retraining
frontend/                   Streamlit app and its Dockerfile
simulator/                  traffic simulator and drift scenarios
monitoring/                 PostgreSQL schema, Prometheus config and alerts, Grafana provisioning and dashboard
scripts/                    data download, model comparison
tests/                      unit tests and tests/integration/
.github/workflows/          CI and CD
docs/screenshots/           images used in this README
```

## Data notes

- `TotalCharges` comes in as text because 11 new customers (tenure 0) have a blank value. They haven't been billed yet, so we set
  it to 0 instead of imputing a median.
- `customerID` is dropped since it is only an identifier.
- All preprocessing is inside the sklearn Pipeline, so it is fitted on training folds only and nothing leaks from the test set.
- MLflow stores our scikit-learn pipelines with skops. The explicit allowlist covers NumPy dtype and the tree-storage classes used
  by our candidate models; only load artifacts from trusted project runs.
- No credentials are committed. The passwords in `docker-compose.yml` (`churn`, `admin`) are for the local stack only; CI uses the
  built-in `GITHUB_TOKEN` to push images.

## How we work

- `main` is protected: no direct pushes; every change goes through a pull request that needs passing CI and an approving review
  from a teammate who is not the author.
- One branch per change, named by type: `feature/...`, `fix/...`, `docs/...`.
- Pull requests describe what changed and how it was tested; reviews leave real comments.
- Merge with a merge commit or rebase, not squash, so the commit history stays readable.

| Area | Owner |
|---|---|
| Docker Compose, CD | Esteban |
| Architecture diagram, model evaluation tests | Liz |
| Traffic simulator | Cara |
| MLflow experiments, Prefect training flow | Yanbing |
| Frontend | Asma |
| Evidently and PostgreSQL monitoring | Fatima |
| Prometheus and Grafana | Alex |
