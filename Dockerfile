# Base image: Python 3.11 slim (for CUDA GPU runtime, swap to nvidia/cuda:12.4.1-runtime-ubuntu22.04 with python3.11)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY config/ ./config/
COPY src/ ./src/
COPY scripts/ ./scripts/

RUN mkdir -p data/raw data/keyframes data/outputs/snapshots data/outputs/reports models

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
