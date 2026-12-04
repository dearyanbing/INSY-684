# Monitoring service (used by docker-compose.yml): every minute runs the Evidently
# drift + performance check on the logged predictions, saves it to Postgres
# (drift_metrics), exposes Prometheus metrics on :8001 and retrains with the
# Prefect flow when drift is detected. Code: src/churn/monitor.py
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Not pip-installed: the code stays under /app so the training flow finds data/
# (mounted from the host) and scripts/download_data.py like in a local checkout.
COPY src/ src/
COPY flows/ flows/
COPY scripts/ scripts/
ENV PYTHONPATH=/app/src:/app/flows

RUN useradd --create-home appuser && mkdir -p /app/data && chown appuser /app/data
USER appuser
EXPOSE 8001
CMD ["python", "-m", "churn.monitor"]
