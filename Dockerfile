FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_ROOT=/app/storage/data \
    MODEL_ROOT=/app/storage/models \
    HF_HOME=/app/storage/huggingface \
    TORCH_HOME=/app/storage/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 libgomp1 libsndfile1 build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check

COPY api/ api/
COPY modules/ modules/
COPY src/ src/
COPY main.py pipeline.py schemas.py synchronizer.py video_aggregator.py \
    whisper_worker.py metrics.py config.yaml ./

RUN useradd --create-home --uid 10001 pipeline \
    && mkdir -p /app/storage \
    && chown -R pipeline:pipeline /app
USER pipeline

EXPOSE 8000
# One API worker: analysis job state and the processing lock are in memory.
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
