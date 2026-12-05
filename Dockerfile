FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /srv

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# MAX_ACTIVATION_ROWS: hard cap on activation rows held in memory at once.
# TEMP_DIR: where calibration sessions spill feature batches.
# STATE_DIR: persisted split-inference credentials, job metadata and shards.
# CREDENTIAL_TTL_SECONDS: default lifetime of a station credential.
ENV MAX_ACTIVATION_ROWS=1024 \
    TEMP_DIR=/data/tmp \
    STATE_DIR=/data/state \
    CREDENTIAL_TTL_SECONDS=30

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
