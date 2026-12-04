# Telco Customer Churn Prediction

INSY 684 group project, McGill MMA (Fall 2026).

Team: Alex Zhao, Yanbing Zhao, Asma Sardar, Fatima Ali, Cara Yu, Liz Li, Esteban Shen

We predict which telecom customers are likely to cancel their service, so the retention team can send offers to the riskiest customers first. The data is the IBM Telco Customer Churn dataset (7,043 customers, about 26.5% churn). This continues our project from the first course.

## Software architecture

Written in Mermaid (diagram as code), GitHub renders it directly. It will change as we build the project.

```mermaid
flowchart LR
    subgraph Training
        A[IBM Telco data] --> B[Prefect training flow<br/>clean, features, 5-fold CV]
        B --> C[MLflow<br/>experiments + model registry]
    end

    subgraph Serving
        C -->|champion model| D[Prediction API]
        E[Frontend] --> D
        F["Traffic simulator"] -->|"Normal and drifted traffic"| D
    end

    subgraph Monitoring
        D -->|predictions + inputs| G[(PostgreSQL)]
        G --> H[Evidently<br/>data / prediction drift]
        H --> G
        D -->|metrics| I[Prometheus]
        G --> J[Grafana dashboard]
        I --> J
    end

    subgraph GitHub
        K[feature/* branches] -->|pull request| L[GitHub Actions CI<br/>unit tests]
        L --> M[main - protected]
    end
```

## Modeling approach

```mermaid
flowchart TD
    A[IBM Telco Customer Churn<br/>7,043 customers] -->|80% training| B[Select the model]
    A -->|20% held out for final evaluation| F
    B -->|5-fold CV, compare by PR-AUC| C[Select best of LR, RF, HistGradientBoosting]
    C -->|fixed decision threshold 0.45| D[Send an offer if score >= 0.45]
    D --> F[Evaluate on 1,409 customers]
```
## Model Evaluation and Performance Monitoring

```mermaid
flowchart TD
    A[Trained Model] --> B[Predicted Probability]
    B --> C[Decision Threshold = 0.45]

    subgraph Evaluation Testing
        C --> D[Boundary Testing: 0.44, 0.45, 0.46]
        C --> E[Edge Case: No Positive Predictions]
        D --> F[Validate Evaluation Logic]
        E --> F
    end

    F --> G[Deployment]
    G --> H[(Prediction Logs)]

    subgraph Performance Monitoring
        H -.-> I[Filter Labeled Predictions]
        I --> J[Check Model Version]
        J --> K[Compare Predictions with Actual Churn]
        K --> L[Accuracy, Precision, Recall, F1]
    end

    L -.-> M[Support Retraining Decisions]

    style D fill:#dcfce7,color:#166534
    style E fill:#dcfce7,color:#166534
    style L fill:#dcfce7,color:#166534
```

## Repository layout

```
src/churn/
    config.py      paths, column lists, threshold, MLflow names
    data.py        load, clean and split the data
    features.py    preprocessing pipeline
    models.py      candidate models, CV and evaluation metrics
    train.py       trains the models, logs them to MLflow, registers the best one
scripts/
    download_data.py
tests/             unit tests, run by CI on every push and pull request
.github/workflows/ci.yml
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python scripts/download_data.py  # no Kaggle account needed
pytest                           # unit tests
make compare                     # logs LR, RF, and gradient boosting; registers the CV winner
make mlflow-ui                   # local UI on http://127.0.0.1:5000 (SQLite)
```

Open http://127.0.0.1:5000 to see the runs under the `telco-churn` experiment and the registered model `telco-churn-classifier` (alias `champion`) under Models. Keep the UI command running in its terminal.

To run MLflow as a persistent local Compose service instead, use:

```bash
make mlflow-compose-up
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make compare
```

The Compose server also provides the UI at http://127.0.0.1:5000. Stop it with `make mlflow-compose-down`. The container stores its database and model artifacts in a named Docker volume.

The Prefect training flow validates data before training:

```bash
python flows/training_flow.py
```

Monitoring code should call `retrain_on_drift(drift_share=...)` with the drift share reported by Evidently; the default retraining threshold is 0.30. The flow skips training below that threshold and trains/registers a new `@champion` when it is reached.

### Prediction API

`src/churn/api.py` (FastAPI) serves the `@champion` model. Train and register a model first, then:

```bash
uvicorn churn.api:app --reload --port 8000   # docs at http://localhost:8000/docs
```

- `GET /health`: whether a model is loaded and prediction logging is on
- `POST /predict`: one customer (the 19 dataset columns) -> `churn_probability`, `send_offer` (score >= 0.45)
- `POST /predict/batch`: a list of customers
- `GET /metrics`: Prometheus metrics (prediction count by decision, score distribution, latency), scraped by `monitoring/prometheus.yml` for Grafana

The model comes from `MODEL_URI` (default `models:/telco-churn-classifier@champion`). If `DATABASE_URL` is set, every prediction is also logged to the PostgreSQL `predictions` table for the Evidently drift report. In Docker Compose the `api` service sets both.

### Live monitoring: Prometheus + Grafana

`docker compose up -d --build --wait` also starts Prometheus (http://localhost:9090) and Grafana (http://localhost:3000, login admin/admin, or view without logging in). Prometheus scrapes the API's `/metrics` every 15 s. Grafana is provisioned from the repo (`monitoring/grafana/`), so the Prometheus data source and the dashboard **Telco churn - prediction API** are there on first start, no setup needed.

The dashboard shows whether the API and model are up, predictions per minute split by offer / no offer, the offer rate, the average churn score, the score distribution and the 95th percentile latency.

Alert rules live in `monitoring/alert_rules.yml` (Prometheus evaluates them; they show in Prometheus under Alerts and in Grafana under Alerting):

- `ChurnApiDown`: the API can't be scraped for 1 minute
- `ChurnModelNotLoaded`: the API is up but has no model, so `/predict` returns 503
- `ChurnOfferRateHigh`: more than 40% of scored customers get an offer over 10 minutes. With the hist_gradient_boosting champion, normal traffic gets offers about 25% of the time (at most 29% in 400-request samples), while the `new_customers` drift scenario pushes it to about 55%, so a jump past 40% is an early sign that incoming customers no longer look like the training data. Response: run the Evidently drift report and, if drift is confirmed, retrain with `retrain_on_drift`. The threshold depends on the model: logistic regression already offers about 45% on normal traffic, so re-check it if the champion changes. The `price_hike` and `fiber_shift` scenarios barely move the offer rate, so those are caught by the Evidently feature drift report, not by this alert.
- `ChurnPredictionSlow`: 95th percentile prediction time above 0.5 s

To see the dashboard move, send traffic with the simulator (normal, then drifted) and watch the offer rate.

Why these tools: Prometheus collects time-series metrics from the running API, and Grafana turns them into dashboards. Evidently answers "has the data changed?" in batch; this pair answers "what is the live service doing right now?".

## Data notes

- `TotalCharges` comes in as text because 11 new customers (tenure 0) have a blank value. They haven't been billed yet, so we set it to 0 instead of imputing a median.
- `customerID` is dropped since it is only an identifier.
- All preprocessing is inside the sklearn Pipeline, so it is fitted on training folds only and nothing leaks from the test set.
- MLflow stores our scikit-learn pipelines with skops. The explicit allowlist covers NumPy dtype and the tree-storage classes used by our candidate models; only load artifacts from trusted project runs because tree-storage objects are intentionally allowed for these internally produced models.

## How we work

- `main` is protected: no direct pushes, changes go through a pull request, CI has to pass and one teammate approves.
- Everyone works on their own `feature/<task>` branch.
- Small commits with clear messages, since the commit history is part of the grade.

Feature branches:

- `feature/docker-compose` (Esteban)
- `feature/architecture-diagram` (Liza) - README diagram and traffic simulator
- `feature/mlflow-experiments` (Yanbing)
- `feature/prefect-training-flow` (Yanbing)
- `feature/frontend` (Asma)
- `feature/monitoring` (Fatima) - Evidently + PostgreSQL
- `feature/grafana-dashboard` (Alex) - Prometheus + Grafana
