PYTHON ?= .venv/bin/python
MLFLOW_TRACKING_URI ?= sqlite:///$(CURDIR)/mlflow.db
export MLFLOW_TRACKING_URI

.PHONY: data compare mlflow-ui mlflow-compose-up mlflow-compose-down

data:
	$(PYTHON) scripts/download_data.py

compare: data
	$(PYTHON) scripts/compare_models.py

# Start the local tracking server/UI backed by the configured tracking store.
mlflow-ui:
	$(PYTHON) -m mlflow server --backend-store-uri "$(MLFLOW_TRACKING_URI)" --host 127.0.0.1 --port 5000

# Start the persistent MLflow container; point clients at it with:
# MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make compare
mlflow-compose-up:
	docker compose -f docker-compose.mlflow.yml up -d

mlflow-compose-down:
	docker compose -f docker-compose.mlflow.yml down
