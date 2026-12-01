# Project guide for Claude

## Project goal

Build an end-to-end MLOps project for predicting churn in the IBM Telco Customer Churn dataset. The prediction service should help a retention team prioritize customers for offers. The NYC Taxi dataset is not allowed for this course project. Explain the problem, dataset, model, architecture, and how to reproduce the project in the README.

The course rubric expects:

- Experiment tracking and model registry (target: MLflow; track candidate runs and register the best model as `@champion`).
- A repeatable training pipeline with workflow orchestration (target: Prefect).
- A deployed prediction path (target: API, with Streamlit frontend; containerized services).
- Monitoring that reports data/prediction drift and has a meaningful response to threshold violations (target: Evidently, PostgreSQL, Prometheus, and Grafana; retraining on drift).
- Clear setup/run instructions, specified dependencies, and reproducible data acquisition.
- Best practices: unit tests, an integration test, linting/formatting, Makefile, pre-commit hooks, and CI/CD. Cloud/IaC is an optional scoring area but improves the project if feasible.

When introducing a technology not covered by the course, document what it does and why it is used. Do not claim a component is complete unless its code and run path exist.

## Team ownership and deliverables

Use the following ownership from the team's task breakdown (target completion: Dec 4). Coordinate interfaces with the owner before changing their subsystem.

| Owner | Branch | Push / initial deliverable | Finish deliverable |
| --- | --- | --- | --- |
| Esteban | `feature/docker-compose` | `docker-compose.yml` skeleton for API and MLflow | All services run in Compose, CD publishes to GHCR, one integration test |
| Liza | `feature/architecture-diagram` | Mermaid architecture diagram in `README.md` | `simulator/simulate.py` for normal and drifted traffic; README setup instructions and screenshots |
| Cara | `feature/mlflow-experiments` | `scripts/compare_models.py` logging LR/RF/GB experiments, plus `make compare` | Select/register best model as `@champion`; MLflow runs as a Compose service |
| Yanbing / ME| `feature/prefect-training-flow` | `flows/training_flow.py` skeleton and Prefect in `requirements.txt` | Real data-validation task; retraining triggered by drift |
| Asma | `feature/frontend` | `frontend/app.py`, a Streamlit form calling `/predict` | `frontend/Dockerfile` as a separate container |
| Fatima | `feature/monitoring` | `monitoring/schema.sql` predictions table | API logs predictions to Postgres; Evidently drift report |
| Alex | `feature/grafana-dashboard` | `monitoring/prometheus.yml` and `/metrics` in `src/churn/api.py` | Grafana dashboard and alert |

 Avoid relying on older branch/owner notes elsewhere in the README if they conflict with this assignment table.

## Yanbing's implementation scope and current status

For the Prefect branch:

1. Keep the flow runnable locally and use the existing training entry point where practical so orchestrated and manual training do not drift apart.
2. The cleaned-data validation is implemented in `src/churn/validation.py`: it checks the required schema, nulls, types, numeric bounds, target values/classes, and churn rate. It reports a concise summary through the Prefect task and has focused unit tests.
3. `retrain_on_drift(drift_share, threshold=0.3)` is implemented in `flows/training_flow.py`. It validates the drift inputs, logs whether retraining is skipped or started, and reuses the normal data/validation/training steps. Monitoring must pass Evidently's computed drift share; the monitoring-to-flow invocation/deployment still needs integration with Fatima's work.
4. The MLflow comparison entry point, `make compare`, environment-configurable tracking URI, and isolated `docker-compose.mlflow.yml` service are implemented. The current service can be merged into Esteban's integrated Compose stack; coordinate before editing his Compose file.
5. Keep dependency declarations, README instructions, and CI aligned with actual runnable commands.

Do not change another owner's files or interfaces without coordination. The same person has both MLflow and Prefect responsibilities; keep those as clearly separable deliverables/commits where practical.

## Existing repository baseline

The checked-out branch is `feature/prefect-training-flow`. The repository includes the `src/churn` package, Prefect flows, a model-comparison script, Makefile, an isolated MLflow Compose service, tests, README, and a basic GitHub Actions pytest workflow. The CSV is downloaded into `data/` and is not tracked. The validation and drift-gated retraining code are implemented, but automatic integration with a monitoring report and deployment is still pending. The API, frontend, Postgres/Evidently/Prometheus/Grafana services, and integrated Compose stack are not present in this branch snapshot. Re-check the actual branch and files before assuming a teammate's work has not landed elsewhere.

## Working conventions

- Preserve the existing package layout under `src/churn`; keep reusable logic out of one-off scripts.
- Keep preprocessing fitted inside the sklearn pipeline to avoid train/test leakage, and preserve the stratified train/test split.
- Do model selection on cross-validation scores from training data; reserve the held-out test set for final evaluation.
- Use small, focused changes, tests, and clear commits. Never commit secrets, local databases, virtual environments, or generated data unless explicitly intended.
- Keep docs factual and update the README when commands, services, ports, or interfaces change.
- Before changing dependencies or APIs, inspect current constraints and consumers; add tests for changed behavior.
